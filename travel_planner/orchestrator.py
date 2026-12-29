"""Runs the team: budget split, parallel research, selection, renegotiation if over budget, then the schedule."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from .budget import (
    RESERVE, Selection, activity_cost, basic_itinerary, cheapest, choose, essentials_cost, itinerary_problems, stay_cost,
)
from .claude_agents import AgentError
from .models import TripRequest

MAX_REVISIONS = 2
Emit = Callable[[dict[str, Any]], Awaitable[None]]


async def plan_trip(req: TripRequest, agents, emit: Emit) -> dict[str, Any]:
    async def say(agent: str, status: str, message: str) -> None:
        await emit({"type": "agent", "agent": agent, "status": status, "message": message})

    def noter(agent: str):
        return lambda message: say(agent, "working", message)

    def money(n: float) -> str:
        return f"{n:,.0f} {req.currency}"

    # 1. Budget agent sets targets. The specialists aim for them; only the total is a hard limit.
    await say("budget", "working", "Splitting the budget")
    split = await agents.budget(req, noter("budget"))
    essentials = essentials_cost(req, split.daily_essentials_per_person)
    spendable = max(0, math.floor(req.budget * (1 - RESERVE)) - essentials)
    weights = split.flights_share + split.stay_share + split.activities_share or 1
    targets = {
        "flights": round(spendable * split.flights_share / weights),
        "stay": round(spendable * split.stay_share / weights),
        "activities": round(spendable * split.activities_share / weights),
    }
    await say("budget", "waiting", f"{money(essentials)} set aside for food and local transport")
    await emit({"type": "targets", "targets": {**targets, "essentials": essentials}})

    # 2. Specialists research at the same time.
    async def research(agent: str, call) -> list:
        await say(agent, "working", "Starting research")
        options = await call
        if not options and agent != "activities":
            raise AgentError(f"The {agent} agent found no options for this trip.")
        await say(agent, "done", f"{len(options)} options found")
        return options

    nightly = targets["stay"] // req.nights
    flights, stays, activities = await _together(
        research("flights", agents.flights(req, targets["flights"], [], noter("flights"))),
        research("stays", agents.stays(req, nightly, [], noter("stays"))),
        research("activities", agents.activities(req, targets["activities"], noter("activities"))),
    )

    # 3. Pick the best combination that fits. If nothing does, send flights and stays back for cheaper ones.
    async def select() -> Selection | None:
        return await asyncio.to_thread(choose, req, flights, stays, activities, essentials)

    await say("budget", "working", "Comparing every flight and stay combination")
    selection = await select()
    for _ in range(MAX_REVISIONS):
        if selection:
            break
        floor = cheapest(req, flights, stays, essentials)
        over = sum(floor.values()) - req.budget
        await say("budget", "working", f"Over by {money(over)} at best. Asking for cheaper options")
        # Cut both in proportion, so together they land on what is actually available.
        ratio = max(0, req.budget - essentials) / max(floor["flights"] + floor["stay"], 1)
        more_flights, more_stays = await _together(
            research("flights", agents.flights(req, int(floor["flights"] * ratio), flights, noter("flights"))),
            research("stays", agents.stays(req, int(floor["stay"] * ratio / req.nights), stays, noter("stays"))),
        )
        flights, stays = flights + more_flights, stays + more_stays
        selection = await select()

    if selection is None:
        floor = cheapest(req, flights, stays, essentials)
        minimum = sum(floor.values())
        await say("budget", "error", f"Short by {money(minimum - req.budget)}")
        return {
            "status": "over_budget", "live": agents.live, "request": req.model_dump(mode="json"),
            "minimum": minimum, "shortfall": minimum - req.budget, "costs": floor,
        }

    assert selection.total <= req.budget
    await say("budget", "done", f"Chosen plan costs {money(selection.total)}")

    # 4. Itinerary agent schedules what was chosen. Code checks it, with one chance to fix.
    itinerary, problems = None, []
    for attempt in range(2):
        await say("itinerary", "working", "Fixing the schedule" if attempt else "Building the day-by-day plan")
        draft = await agents.itinerary(req, selection, problems, noter("itinerary"))
        problems = itinerary_problems(draft, req, selection)
        if not problems:
            itinerary = draft
            break
    fallback = itinerary is None
    if fallback:
        itinerary = basic_itinerary(req, selection)
    await say("itinerary", "done", "Schedule built by rule after two failed drafts" if fallback else "Schedule checked")

    return {
        "status": "ok",
        "live": agents.live,
        "request": req.model_dump(mode="json"),
        "costs": selection.costs,
        "total": selection.total,
        "remaining": req.budget - selection.total,
        "used_reserve": selection.used_reserve,
        "rationale": split.rationale,
        "flight": _public(selection.flight, selection.costs["flights"]),
        "stay": _public(selection.stay, selection.costs["stay"]),
        "activities": {k: _public(a, activity_cost(req, a)) for k, a in selection.activities.items()},
        "alternatives": {
            "flights": [_public(f, f.cost) for f in flights if f is not selection.flight],
            "stays": [_public(s, stay_cost(req, s)) for s in stays if s is not selection.stay],
        },
        "itinerary": itinerary.model_dump(),
    }


async def _together(*jobs) -> list:
    """Run jobs at once. If one fails, stop the others rather than paying for work nobody will use."""
    tasks = [asyncio.ensure_future(j) for j in jobs]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _public(option, cost: int) -> dict[str, Any]:
    data = option.model_dump()
    url = data.get("source_url")
    try:
        ok = bool(url) and urlsplit(url).scheme in ("http", "https")
    except ValueError:
        ok = False
    data["source_url"] = url if ok else None  # links reach the page, so web addresses only
    data["cost"] = cost
    return data
