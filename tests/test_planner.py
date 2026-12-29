import asyncio
import datetime as dt
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from travel_planner.app import app
from travel_planner.budget import basic_itinerary, choose, day_windows, itinerary_problems
from travel_planner.claude_agents import AgentError, ClaudeAgents
from travel_planner.demo_agents import DemoAgents
from travel_planner.models import Activity, Flight, Stay, TripRequest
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
    scheduled = [i["activity_id"] for d in plan["itinerary"]["days"] for i in d["items"]]
    assert sorted(scheduled) == sorted(plan["activities"])
    assert len(plan["itinerary"]["days"]) == nights + 1


def flight(price=100, q=5, arrival=None, departure=None):
    return Flight(airline="F", summary="", total_price=price, arrival=arrival, departure=departure, quality=q, why="", source_url=None)


def stay(price=50, q=5):
    return Stay(name="S", area="", nightly_price=price, quality=q, why="", source_url=None)


def act(price=10, hours=2, q=5, when="any"):
    return Activity(name="A", area="", category="x", price_per_person=price, duration_hours=hours, best_time=when, quality=q, why="", source_url=None)


def test_exact_budget_fits_by_releasing_reserve_and_one_less_does_not():
    f, s = flight(100.2), stay(50)  # 101 + 250 + 49
    assert choose(trip(budget=400), [f], [s], [], 49).used_reserve
    assert choose(trip(budget=399), [f], [s], [], 49) is None


def test_better_options_win_when_affordable():
    picked = choose(trip(budget=5000), [flight(100, 4), flight(500, 9)], [stay(50, 4), stay(150, 9)], [], 0)
    assert (picked.flight.quality, picked.stay.quality) == (9, 9)


def test_overnight_arrival_leaves_first_day_empty():
    f = flight(arrival="2027-04-11T06:30", departure="2027-04-15T09:00")
    windows = day_windows(trip(), f)
    assert windows[0].capacity == 0 and windows[-1].capacity == 0 and windows[1].capacity > 0


def test_evening_activities_get_evenings():
    f = flight(arrival="2027-04-10T10:00", departure="2027-04-15T19:00")
    req = trip(budget=9000)
    sel = choose(req, [f], [stay()], [act(when="evening") for _ in range(8)], 0)
    assert len(sel.activities) == 5  # six dates, and the last evening is spent flying
    starts = [i.start for d in basic_itinerary(req, sel).days for i in d.items]
    assert starts == ["18:00"] * 5


def test_unreadable_times_fall_back():
    assert day_windows(trip(), flight(arrival="soon")) == day_windows(trip(), flight())


def test_itinerary_checks_catch_bad_schedules():
    req = trip()
    sel = choose(req, [flight(departure="2027-04-15T12:00")], [stay()], [act(), act(20, 3)], 0)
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
    assert "flight home" in broken(lambda p: p.days[-1].items.append(item.model_copy(update={"start": "20:00"})))
    assert "not HH:MM" in broken(lambda p: p.days[1].items.append(item.model_copy(update={"start": "noon"})))
    assert "days must be" in broken(lambda p: p.days.pop())


def test_over_budget_triggers_renegotiation():
    calls = []

    class Spy(DemoAgents):
        async def flights(self, req, target, rejected, note):
            calls.append((target, len(rejected)))
            return await super().flights(req, target, rejected, note)

    plan, _ = run(trip(budget=200), Spy(delay=0))
    assert plan["status"] == "over_budget" and plan["shortfall"] > 0
    assert len(calls) == 3 and calls[1][1] == 3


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
        async def flights(self, *a):
            return [flight().model_copy(update={"source_url": "javascript:alert(1)"})]

    assert run(trip(), Linked(delay=0))[0]["flight"]["source_url"] is None


@pytest.mark.parametrize("bad", [{"end_date": "2027-04-10"}, {"end_date": "2027-06-10"}, {"budget": 0}, {"travelers": 0}, {"origin": "  "}])
def test_bad_requests_rejected(bad):
    with pytest.raises(ValidationError):
        trip(**bad)


# -------------------------------------------------------------- Claude backend, with a fake client


class FakeStream:
    def __init__(self, message):
        self.message = message

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def __aiter__(self):
        for block in self.message.content:
            yield SimpleNamespace(type="content_block_stop", content_block=block)

    async def get_final_message(self):
        return self.message


def fake_agents(*messages):
    sent, queue = [], list(messages)

    def stream(**kw):
        sent.append({**kw, "messages": list(kw["messages"])})
        return FakeStream(queue.pop(0))

    return ClaudeAgents(SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))), sent


def msg(stop, *content, container=None):
    return SimpleNamespace(stop_reason=stop, content=list(content), container=container)


def text(value):
    return SimpleNamespace(type="text", text=value)


GOOD = text(json.dumps({"options": [stay().model_dump()]}))
SEARCH = SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "hotels"})


def ask_stays(agents):
    notes = []

    async def note(m):
        notes.append(m)

    return asyncio.run(agents.stays(trip(), 100, [], note)), notes


def test_claude_resumes_paused_turn_and_reports_searches():
    agents, sent = fake_agents(
        msg("pause_turn", SEARCH, container=SimpleNamespace(id="c1")), msg("end_turn", text("thinking aloud"), GOOD))
    options, notes = ask_stays(agents)
    assert options[0].name == "S" and notes == ["Searching: hotels"]
    assert sent[1]["container"] == "c1" and sent[1]["messages"][-1]["role"] == "assistant"


def test_claude_retries_schema_failure_then_gives_up():
    agents, sent = fake_agents(msg("schema_enforcement_failed"), msg("end_turn", GOOD))
    assert ask_stays(agents)[0] and len(sent) == 2
    agents, _ = fake_agents(msg("max_tokens"), msg("end_turn", text("{}")))
    with pytest.raises(AgentError):
        ask_stays(agents)


def test_claude_refusal_is_an_error():
    with pytest.raises(AgentError, match="declined"):
        ask_stays(fake_agents(msg("refusal"))[0])


# ------------------------------------------------------------------------------- web


def test_api_streams_progress_then_result():
    body = {**trip().model_dump(mode="json"), "mode": "demo"}
    with TestClient(app) as client:
        lines = [json.loads(x) for x in client.post("/api/plan", json=body).text.splitlines()]
        assert lines[-1]["plan"]["status"] == "ok"
        assert {e["agent"] for e in lines if e["type"] == "agent"} == {"budget", "flights", "stays", "activities", "itinerary"}
        assert client.get("/").status_code == 200
        assert client.post("/api/plan", json={**body, "budget": -1}).status_code == 422
