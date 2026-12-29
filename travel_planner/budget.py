"""Budget and timing rules. Plain code, because a hard limit should not depend on a model's arithmetic."""

from __future__ import annotations

import datetime as dt
import math
from bisect import bisect_right
from dataclasses import dataclass

from .models import Activity, Flight, Itinerary, ItineraryDay, ItineraryItem, Stay, TripRequest

RESERVE = 0.05  # kept back for price drift; released only if nothing else fits
HOURS = {"relaxed": 5, "balanced": 9, "packed": 12}  # sightseeing window per full day
DAY_START, DAY_END = 9 * 60, 22 * 60
GAP = 60  # travel/meal time between activities
AFTER_LANDING, BEFORE_TAKEOFF = 120, 180
MAX_ACTIVITIES = 13  # the search below is exhaustive: 2**13 subsets
PREFERRED = {"morning": 9 * 60, "any": 9 * 60, "afternoon": 13 * 60, "evening": 18 * 60}


@dataclass(frozen=True)
class Window:
    """Usable minutes in one day. `limit` is the hard end, `hours` the pace-based allowance."""

    date: dt.date
    start: int
    limit: int
    hours: int

    @property
    def capacity(self) -> int:
        return max(0, min(self.limit - self.start, self.hours))


@dataclass
class Selection:
    flight: Flight
    stay: Stay
    activities: dict[str, Activity]
    costs: dict[str, int]
    used_reserve: bool

    @property
    def total(self) -> int:
        return sum(self.costs.values())


def essentials_cost(req: TripRequest, per_person_day: float) -> int:
    return math.ceil(per_person_day * req.travelers * len(req.dates))


def stay_cost(req: TripRequest, stay: Stay) -> int:
    return math.ceil(stay.nightly_price * req.nights)


def activity_cost(req: TripRequest, a: Activity) -> int:
    return math.ceil(a.price_per_person * req.travelers)


def parse_local(value: str | None, default: dt.datetime) -> dt.datetime:
    try:
        return dt.datetime.fromisoformat(value).replace(tzinfo=None) if value else default
    except ValueError:
        return default


def day_windows(req: TripRequest, flight: Flight) -> list[Window]:
    """What each day has room for, given when the flights land and leave (2pm if unknown)."""
    two_pm = dt.time(14)
    arrive = parse_local(flight.arrival, dt.datetime.combine(req.start_date, two_pm))
    leave = parse_local(flight.departure, dt.datetime.combine(req.end_date, two_pm))
    earliest = arrive + dt.timedelta(minutes=AFTER_LANDING)
    latest = leave - dt.timedelta(minutes=BEFORE_TAKEOFF)
    windows = []
    for day in req.dates:
        midnight = dt.datetime.combine(day, dt.time())
        start = max(DAY_START, math.ceil((earliest - midnight).total_seconds() / 60))
        limit = min(DAY_END, math.floor((latest - midnight).total_seconds() / 60))
        windows.append(Window(day, start, limit, HOURS[req.pace] * 60))
    return windows


def _suits(a: Activity, w: Window, others: list[Activity]) -> bool:
    """Evening things need a free evening, one per day. Morning things need the morning."""
    if a.best_time == "evening":
        needed = PREFERRED["evening"] + min(math.ceil(a.duration_hours * 60), DAY_END - PREFERRED["evening"])
        return w.limit >= needed and all(o.best_time != "evening" for o in others)
    return a.best_time != "morning" or w.start < 12 * 60


def pack(activities: dict[str, Activity], windows: list[Window]) -> list[list[str]] | None:
    """Assign activities to days, longest first onto the emptiest day. None if they don't fit."""
    days: list[list[str]] = [[] for _ in windows]
    used = [0] * len(windows)
    for key in sorted(activities, key=lambda k: -activities[k].duration_hours):
        minutes = math.ceil(activities[key].duration_hours * 60)
        best = None
        for i, w in enumerate(windows):
            if not _suits(activities[key], w, [activities[k] for k in days[i]]):
                continue
            need = minutes + (GAP if days[i] else 0)
            # A single long outing may exceed the pace allowance if it has the day to itself.
            room = w.capacity if days[i] or minutes <= w.capacity else w.limit - w.start
            if used[i] + need <= room and (best is None or used[i] < used[best]):
                best = i
        if best is None:
            return None
        used[best] += minutes + (GAP if days[best] else 0)
        days[best].append(key)
    return days


def _activity_frontier(
    req: TripRequest, activities: dict[str, Activity], windows: list[Window]
) -> list[tuple[int, int, tuple[str, ...]]]:
    """Every (cost, value, ids) subset that fits the calendar and beats all cheaper ones."""
    keys = list(activities)
    subsets: list[tuple[int, int, tuple[str, ...]]] = [(0, 0, ())]
    for key in keys:
        cost, value = activity_cost(req, activities[key]), activities[key].quality
        subsets += [(c + cost, v + value, ids + (key,)) for c, v, ids in subsets]
    subsets.sort(key=lambda s: (s[0], -s[1]))
    frontier: list[tuple[int, int, tuple[str, ...]]] = []
    for s in subsets:
        if (not frontier or s[1] > frontier[-1][1]) and pack({k: activities[k] for k in s[2]}, windows) is not None:
            frontier.append(s)
    return frontier


def choose(
    req: TripRequest,
    flights: list[Flight],
    stays: list[Stay],
    activities: list[Activity],
    essentials: int,
) -> Selection | None:
    """Best-rated combination whose total is within budget, or None if there isn't one."""
    pool = {f"A{i + 1}": a for i, a in enumerate(activities[:MAX_ACTIVITIES])}
    cache: dict[tuple, list] = {}

    def frontier_for(flight: Flight) -> list:
        windows = day_windows(req, flight)
        key = tuple((w.start, w.limit) for w in windows)
        if key not in cache:
            cache[key] = _activity_frontier(req, pool, windows)
        return cache[key]

    reserve = math.ceil(req.budget * RESERVE)
    for held_back in (reserve, 0):
        best = None
        for flight in flights:
            for stay in stays:
                fixed = flight.cost + stay_cost(req, stay) + essentials
                left = req.budget - held_back - fixed
                if left < 0:
                    continue
                frontier = frontier_for(flight)
                top = max(frontier[-1][1], 1)
                cost, value, ids = frontier[bisect_right(frontier, left, key=lambda s: s[0]) - 1]
                score = 3 * flight.quality + 4 * stay.quality + 30 * value / top
                rank = (score, -(fixed + cost))
                if best is None or rank > best[0]:
                    best = (rank, flight, stay, ids, cost)
        if best:
            _, flight, stay, ids, cost = best
            return Selection(
                flight,
                stay,
                {k: pool[k] for k in ids},
                {
                    "flights": flight.cost,
                    "stay": stay_cost(req, stay),
                    "activities": cost,
                    "essentials": essentials,
                },
                used_reserve=held_back == 0,
            )
    return None


def cheapest(req: TripRequest, flights: list[Flight], stays: list[Stay], essentials: int) -> dict[str, int]:
    return {
        "flights": min(f.cost for f in flights),
        "stay": min(stay_cost(req, s) for s in stays),
        "activities": 0,
        "essentials": essentials,
    }


# ------------------------------------------------------------------- itinerary


def clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _minutes(text: str) -> int | None:
    try:
        t = dt.time.fromisoformat(text)
    except ValueError:
        return None
    return t.hour * 60 + t.minute


def itinerary_problems(plan: Itinerary, req: TripRequest, sel: Selection) -> list[str]:
    """Check a schedule against what was actually booked. Empty means it holds together."""
    problems = []
    windows = {w.date.isoformat(): w for w in day_windows(req, sel.flight)}
    if [d.date for d in plan.days] != list(windows):
        return [f"days must be exactly {', '.join(windows)} in order"]
    seen: list[str] = []
    for day in plan.days:
        w = windows[day.date]
        busy_until, previous = 0, -1
        for item in day.items:
            start = _minutes(item.start)
            if start is None:
                problems.append(f"{day.date}: '{item.start}' is not HH:MM")
                continue
            if start < previous:
                problems.append(f"{day.date}: items are not in time order at {item.start}")
            previous = start
            if start < busy_until:
                problems.append(f"{day.date}: '{item.title}' overlaps the activity before it")
            if item.activity_id is None:
                continue
            seen.append(item.activity_id)
            activity = sel.activities.get(item.activity_id)
            if activity is None:
                problems.append(f"{day.date}: {item.activity_id} was not booked")
                continue
            busy_until = start + math.ceil(activity.duration_hours * 60)
            if start < w.start and w.start > DAY_START:
                problems.append(f"{day.date}: {item.activity_id} starts before {clock(min(w.start, 1439))}, too soon after landing")
            if busy_until > w.limit and w.limit < DAY_END:
                problems.append(f"{day.date}: {item.activity_id} ends after {clock(max(w.limit, 0))}, too close to the flight home")
            elif busy_until > 24 * 60:
                problems.append(f"{day.date}: {item.activity_id} runs past midnight")
    for key in sel.activities:
        if seen.count(key) != 1:
            problems.append(f"{key} must appear exactly once, found {seen.count(key)}")
    return problems


def basic_itinerary(req: TripRequest, sel: Selection) -> Itinerary:
    """A valid schedule built by rule. Demo mode uses it, and it is the fallback for a bad model schedule."""
    windows = day_windows(req, sel.flight)
    packed = pack(sel.activities, windows)
    assert packed is not None  # choose() only returns selections that pack
    order = {"morning": 0, "any": 1, "afternoon": 2, "evening": 3}
    days = []
    for i, (w, keys) in enumerate(zip(windows, packed)):
        keys.sort(key=lambda k: order[sel.activities[k].best_time])
        lengths = [math.ceil(sel.activities[k].duration_hours * 60) for k in keys]
        items = []
        cursor = w.start
        for n, key in enumerate(keys):
            a = sel.activities[key]
            remaining = sum(lengths[n:]) + GAP * (len(keys) - n - 1)
            start = max(cursor, min(PREFERRED[a.best_time], w.limit - remaining))
            items.append(ItineraryItem(start=clock(start), title=a.name, detail=f"{a.area}. {a.why}", activity_id=key))
            cursor = start + lengths[n] + GAP
        if i == 0:
            theme = "Arrive and settle in"
        elif i == len(windows) - 1:
            theme = "Last looks and home"
        else:
            theme = sel.activities[keys[0]].category.capitalize() if keys else "Open day"
        days.append(ItineraryDay(date=w.date.isoformat(), theme=theme, items=items))
    return Itinerary(
        overview=f"{req.nights} nights in {req.destination}, staying at {sel.stay.name}.",
        days=days,
        tips=["Prices move. Recheck the flight and the stay before you book either."],
    )
