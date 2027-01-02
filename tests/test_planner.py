import asyncio
import datetime as dt
import json
import sys

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from travel_planner import app as web, claude_code
from travel_planner.app import app
from travel_planner.budget import basic_itinerary, choose, day_windows, itinerary_problems
from travel_planner.claude_agents import ClaudeAgents
from travel_planner.claude_code import AgentError
from travel_planner.demo_agents import DemoAgents
from travel_planner.models import Activity, Stay, Transport, TripRequest
from travel_planner.orchestrator import plan_trip


def trip(**kw):
    base = dict(origin="Mumbai", destination="Lisbon", start_date="2027-04-10", end_date="2027-04-15",
                travelers=2, budget=3500, interests=["food", "history"])
    return TripRequest(**{**base, **kw})


def run(req, agents=None):
    events = []

    async def emit(e):
        events.append(e)

    return asyncio.run(plan_trip(req, agents or DemoAgents(delay=0), emit)), events


@pytest.mark.parametrize("budget", [900, 1500, 2000, 2600, 3500, 6000, 20000])
@pytest.mark.parametrize("pace", ["relaxed", "balanced", "packed"])
@pytest.mark.parametrize("nights", [1, 5, 14])
@pytest.mark.parametrize("destination", ["Lisbon", "Oslo", "Hanoi"])
def test_never_exceeds_budget_and_schedule_is_valid(budget, pace, nights, destination):
    req = trip(budget=budget, pace=pace, destination=destination, end_date=dt.date(2027, 4, 10) + dt.timedelta(days=nights))
    plan, _ = run(req)
    if plan["status"] == "over_budget":
        assert plan["minimum"] == sum(plan["costs"].values()) > budget
        return
    assert plan["total"] == sum(plan["costs"].values()) <= budget
    assert plan["remaining"] == budget - plan["total"]
    assert plan["costs"]["activities"] == sum(a["cost"] for a in plan["activities"].values())
    items = [i for d in plan["itinerary"]["days"] for i in d["items"]]
    scheduled = [i["activity_id"] for i in items if i["activity_id"]]
    assert sorted(scheduled) == sorted(plan["activities"])
    assert len(plan["itinerary"]["days"]) == nights + 1
    assert items[0]["title"] == f"Arrive in {destination}" and items[-1]["title"] == "Head home to Mumbai"
    for day in plan["itinerary"]["days"]:
        assert [i["start"] for i in day["items"]] == sorted(i["start"] for i in day["items"])


def ride(price=100, q=5, arrival=None, departure=None, mode="flight"):
    return Transport(mode=mode, operator="F", summary="", total_price=price, arrival=arrival, departure=departure, quality=q, why="", source_url=None)


def stay(price=50, q=5):
    return Stay(name="S", area="", nightly_price=price, quality=q, why="", source_url=None)


def act(price=10, hours=2, q=5, when="any"):
    return Activity(name="A", area="", category="x", price_per_person=price, duration_hours=hours, best_time=when, quality=q, why="", source_url=None)


def test_exact_budget_fits_by_releasing_reserve_and_one_less_does_not():
    f, s = ride(100.2), stay(50)  # 101 + 250 + 49
    assert choose(trip(budget=400), [f], [s], [], 49).used_reserve
    assert choose(trip(budget=399), [f], [s], [], 49) is None


def test_better_options_win_when_affordable():
    picked = choose(trip(budget=5000), [ride(100, 4), ride(500, 9)], [stay(50, 4), stay(150, 9)], [], 0)
    assert (picked.transport.quality, picked.stay.quality) == (9, 9)


def test_overnight_arrival_leaves_first_day_empty():
    f = ride(arrival="2027-04-11T06:30", departure="2027-04-15T09:00")
    windows = day_windows(trip(), f)
    assert windows[0].capacity == 0 and windows[-1].capacity == 0 and windows[1].capacity > 0


def test_evening_activities_get_evenings():
    f = ride(arrival="2027-04-10T10:00", departure="2027-04-15T19:00")
    req = trip(budget=9000)
    sel = choose(req, [f], [stay()], [act(when="evening") for _ in range(8)], 0)
    assert len(sel.activities) == 5  # six dates, and the last evening is spent flying
    starts = [i.start for d in basic_itinerary(req, sel).days for i in d.items if i.activity_id]
    assert starts == ["18:00"] * 5


def test_time_lost_at_each_end_depends_on_the_transport():
    times = dict(arrival="2027-04-10T12:00", departure="2027-04-15T15:00")
    fly, drive = (day_windows(trip(), ride(mode=m, **times)) for m in ("flight", "car"))
    assert (fly[0].start, fly[-1].limit) == (14 * 60, 12 * 60)
    assert (drive[0].start, drive[-1].limit) == (12 * 60 + 30, 14 * 60 + 30)


@pytest.mark.parametrize("modes", [["train"], ["bus", "car"], ["ferry"], ["flight"]])
@pytest.mark.parametrize("budget", [600, 4000])
def test_only_the_chosen_transport_is_used(modes, budget):
    plan, _ = run(trip(transport=modes, budget=budget))
    if plan["status"] == "ok":
        assert {t["mode"] for t in [plan["transport"], *plan["alternatives"]["transport"]]} <= set(modes)
    else:
        assert budget == 600


def test_unwanted_transport_is_dropped_even_if_an_agent_offers_it():
    class Flyer(DemoAgents):
        async def transport(self, *a):
            return [ride(), *([ride(mode="train")] if self.train else [])]

    agents = Flyer(delay=0)
    agents.train = True
    plan, _ = run(trip(transport=["train"]), agents)
    assert plan["transport"]["mode"] == "train" and plan["alternatives"]["transport"] == []
    agents.train = False
    with pytest.raises(AgentError, match="by train"):
        run(trip(transport=["train"]), agents)


def test_unreadable_times_fall_back():
    assert day_windows(trip(), ride(arrival="soon")) == day_windows(trip(), ride())


def test_itinerary_checks_catch_bad_schedules():
    req = trip()
    sel = choose(req, [ride(departure="2027-04-15T12:00")], [stay()], [act(), act(20, 3)], 0)
    good = basic_itinerary(req, sel)
    assert itinerary_problems(good, req, sel) == []

    def broken(change):
        plan = good.model_copy(deep=True)
        change(plan)
        return " ".join(itinerary_problems(plan, req, sel))

    item = next(i for d in good.days for i in d.items)
    assert "exactly once" in broken(lambda p: [d.items.clear() for d in p.days])
    assert "not booked" in broken(lambda p: p.days[1].items.append(item.model_copy(update={"activity_id": "A99", "start": "21:00"})))
    assert "too soon" in broken(lambda p: p.days[0].items.insert(0, item.model_copy(update={"start": "08:00"})))
    assert "journey home" in broken(lambda p: p.days[-1].items.append(item.model_copy(update={"start": "20:00"})))
    assert "not HH:MM" in broken(lambda p: p.days[1].items.append(item.model_copy(update={"start": "noon"})))
    assert "days must be" in broken(lambda p: p.days.pop())


def test_over_budget_triggers_renegotiation():
    calls = []

    class Spy(DemoAgents):
        async def transport(self, req, target, rejected, note):
            calls.append((target, len(rejected)))
            return await super().transport(req, target, rejected, note)

    plan, _ = run(trip(budget=200), Spy(delay=0))
    assert plan["status"] == "over_budget" and plan["shortfall"] > 0
    assert len(calls) == 3 and calls[1][1] == 7


def test_bad_model_schedule_is_retried_then_replaced():
    seen = []

    class Sloppy(DemoAgents):
        async def itinerary(self, req, sel, problems, note):
            seen.append(problems)
            plan = basic_itinerary(req, sel)
            plan.days.pop()
            return plan

    plan, _ = run(trip(), Sloppy(delay=0))
    assert len(seen) == 2 and seen[1]
    assert len(plan["itinerary"]["days"]) == 6


def test_unsafe_links_are_dropped():
    class Linked(DemoAgents):
        async def transport(self, *a):
            return [ride().model_copy(update={"source_url": "javascript:alert(1)"})]

    assert run(trip(), Linked(delay=0))[0]["transport"]["source_url"] is None


@pytest.mark.parametrize("bad", [{"end_date": "2027-04-10"}, {"end_date": "2027-06-10"}, {"budget": 0}, {"travelers": 0}, {"origin": "  "}, {"transport": ["teleport"]}])
def test_bad_requests_rejected(bad):
    with pytest.raises(ValidationError):
        trip(**bad)


# ----------------------------------------------------------- Claude backend, with a fake Claude Code

INIT = {"type": "system", "subtype": "init", "apiKeySource": "none"}
SEARCH = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebSearch", "input": {"query": "hotels"}}]}}
FINE = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": False}}


def answer(value, **kw):
    return {"type": "result", "subtype": "success", "is_error": False, "structured_output": value, **kw}


GOOD = answer({"options": [stay().model_dump()]})


def ask_stays(monkeypatch, *runs):
    """Each run is the list of events one Claude Code process would print."""
    queue, notes, prompts = list(runs), [], []

    async def stream(system, prompt, schema, search):
        prompts.append(prompt)
        for event in queue.pop(0):
            yield event

    async def note(m):
        notes.append(m)

    monkeypatch.setattr(claude_code, "stream", stream)
    return asyncio.run(ClaudeAgents().stays(trip(), 100, [], note)), notes, prompts


def test_claude_answer_is_parsed_and_searches_reported(monkeypatch):
    options, notes, _ = ask_stays(monkeypatch, [INIT, FINE, SEARCH, GOOD])
    assert options[0].name == "S" and notes == ["Searching: hotels"]


def test_claude_bad_answer_is_retried_once(monkeypatch):
    failed = answer(None, is_error=True, subtype="error_max_structured_output_retries")
    options, _, prompts = ask_stays(monkeypatch, [INIT, failed], [INIT, GOOD])
    assert options and len(prompts) == 2
    with pytest.raises(AgentError, match="usable answer"):
        ask_stays(monkeypatch, [INIT, answer({})], [INIT, answer(None)])


@pytest.mark.parametrize("event, message", [
    ({**INIT, "apiKeySource": "ANTHROPIC_API_KEY"}, "API key"),
    ({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": True}}, "extra usage"),
    ({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1798571400}}, "It resets"),
    (answer(None, is_error=True, result="Not signed in"), "Not signed in"),
])
def test_claude_stops_rather_than_costing_extra(monkeypatch, event, message):
    with pytest.raises(AgentError, match=message):
        ask_stays(monkeypatch, [event, GOOD])


def test_claude_ending_without_an_answer_is_an_error(monkeypatch):
    with pytest.raises(AgentError, match="without an answer"):
        ask_stays(monkeypatch, [INIT])


def test_claude_never_sees_api_billing_settings(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.setenv(name, "x")
    assert not [k for k in claude_code._environment() if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))]
    assert "PATH" in {k.upper() for k in claude_code._environment()}


FAKE_CLAUDE = """
import json, os, sys, time
if sys.argv[1] == "auth":
    print(json.dumps({"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": os.environ["FAKE_PLAN"]}))
else:
    prompt = sys.stdin.buffer.read().decode()
    print("not json")
    print(json.dumps({"type": "echo", "prompt": prompt, "args": sys.argv[1:], "key": os.environ.get("ANTHROPIC_API_KEY")}), flush=True)
    time.sleep(60)
"""


@pytest.fixture
def fake_claude(monkeypatch, tmp_path):
    """A real child process standing in for Claude Code."""
    script = tmp_path / "fake.py"
    script.write_text(FAKE_CLAUDE)
    real, started = asyncio.create_subprocess_exec, []

    async def spawn(command, *args, **kw):
        started.append(await real(sys.executable, str(script), *args, **kw))
        return started[-1]

    monkeypatch.setattr(claude_code, "_command", lambda: "claude")
    monkeypatch.setattr(claude_code.asyncio, "create_subprocess_exec", spawn)
    return started


@pytest.mark.parametrize("plan, ready", [("pro", True), ("max", True), ("free", False), ("", False)])
def test_live_mode_needs_a_paid_plan(monkeypatch, fake_claude, plan, ready):
    monkeypatch.setenv("FAKE_PLAN", plan)
    assert asyncio.run(claude_code.plan_ready()) is ready


def test_live_mode_needs_claude_code(monkeypatch):
    monkeypatch.setattr(claude_code, "_command", lambda: None)
    assert asyncio.run(claude_code.plan_ready()) is False


def test_process_gets_prompt_by_stdin_and_is_stopped(monkeypatch, fake_claude, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")

    async def first_event():
        events = claude_code.stream("system", "to Málaga & back", {"type": "object"}, True)
        event = await events.__anext__()
        await events.aclose()
        return event

    event = asyncio.run(first_event())
    assert event["prompt"] == "to Málaga & back" and "to Málaga & back" not in event["args"]
    assert event["key"] is None and event["args"][event["args"].index("--tools") + 1] == "WebSearch"
    assert fake_claude[0].returncode is not None
    assert "exited" not in caplog.text  # ending it on purpose is not a crash


def test_slow_claude_times_out_and_is_stopped(monkeypatch, fake_claude):
    monkeypatch.setattr(claude_code, "TIMEOUT", 2)
    with pytest.raises(AgentError, match="too long"):
        asyncio.run(claude_code.ask("system", "prompt", {}, False, None))
    assert fake_claude[0].returncode is not None


# ------------------------------------------------------------------------------- web


def test_api_streams_progress_then_result():
    body = {**trip().model_dump(mode="json"), "mode": "demo"}
    with TestClient(app) as client:
        lines = [json.loads(x) for x in client.post("/api/plan", json=body).text.splitlines()]
        assert lines[-1]["plan"]["status"] == "ok"
        assert {e["agent"] for e in lines if e["type"] == "agent"} == {"budget", "transport", "stays", "activities", "itinerary"}
        assert client.get("/").status_code == 200
        assert client.post("/api/plan", json={**body, "budget": -1}).status_code == 422


def swap_body(plan, **kw):
    """What the page sends: the plan's own options, with the picks first."""
    alt = plan["alternatives"]
    return {
        "request": plan["request"], "mode": "demo", "essentials": plan["costs"]["essentials"], "rationale": plan["rationale"],
        "transport": [plan["transport"], *alt["transport"]], "stays": [plan["stay"], *alt["stays"]],
        "wanted": list(plan["activities"].values()), "spare": alt["activities"], "strict": False, **kw,
    }


def post_swap(body):
    with TestClient(app) as client:
        return json.loads(client.post("/api/swap", json=body).text.splitlines()[-1])


def names(plan):
    return sorted(a["name"] for a in plan["activities"].values())


@pytest.mark.parametrize("budget", [2600, 3500, 6000])
def test_swapping_transport_or_stay_keeps_every_option_and_the_budget(budget):
    plan, _ = run(trip(budget=budget))
    for kind, one in (("transport", "transport"), ("stays", "stay")):
        for pick in plan["alternatives"][kind]:
            rest = [o for o in [plan[one], *plan["alternatives"][kind]] if o != pick]
            last = post_swap(swap_body(plan, **{kind: [pick, *rest]}))
            if last["type"] == "error":
                other = plan["costs"]["stay" if one == "transport" else "transport"]
                assert pick["cost"] + other + plan["costs"]["essentials"] > budget and "over your budget" in last["message"]
                continue
            new = last["plan"]
            assert new[one] == pick and new["total"] == sum(new["costs"].values()) <= budget
            assert sorted(names(new) + new["dropped"]) == names(plan)
            assert len(new["alternatives"][kind]) == len(plan["alternatives"][kind])
            assert len(new["activities"]) + len(new["alternatives"]["activities"]) == 13


def test_swapping_one_activity_leaves_the_others_alone():
    plan, _ = run(trip(budget=6000))
    gone, *kept = plan["activities"].values()
    new = post_swap(swap_body(plan, wanted=kept, spare=[gone, *plan["alternatives"]["activities"]], strict=True))["plan"]
    assert names(new) == sorted(a["name"] for a in kept)
    assert gone["name"] in [a["name"] for a in new["alternatives"]["activities"]]


def test_an_activity_that_does_not_fit_is_refused():
    plan, _ = run(trip(budget=3500))
    huge = {**next(iter(plan["activities"].values())), "name": "Too dear", "price_per_person": 9999}
    last = post_swap(swap_body(plan, wanted=[*plan["activities"].values()][1:] + [huge], strict=True))
    assert last["type"] == "error" and "doesn't fit" in last["message"]


def test_live_plan_without_a_claude_plan_explains_itself(monkeypatch):
    async def no():
        return False

    monkeypatch.setattr(web, "plan_ready", no)
    with TestClient(app) as client:
        assert client.get("/api/config").json() == {"live_ready": False}
        last = json.loads(client.post("/api/plan", json={**trip().model_dump(mode="json"), "mode": "live"}).text.splitlines()[-1])
        assert last["type"] == "error" and "Claude plan" in last["message"]
