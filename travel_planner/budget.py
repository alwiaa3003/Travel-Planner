"""Budget and timing rules. Plain code, because a hard limit should not depend on a model's arithmetic."""

from __future__ import annotations

import datetime as dt
import math
from bisect import bisect_right
from dataclasses import dataclass

from .models import Activity, Itinerary, ItineraryDay, ItineraryItem, Stay, Transport, TripRequest

RESERVE = 0.05  # kept back for price drift; released only if nothing else fits
HOURS = {"relaxed": 5, "balanced": 9, "packed": 12}  # sightseeing window per full day
DAY_START, DAY_END = 9 * 60, 22 * 60
GAP = 60  # travel/meal time between activities
# Minutes lost after arriving and before leaving: airports are slow, your own car is not.
BUFFERS = {"flight": (120, 180), "train": (45, 60), "bus": (45, 60), "car": (30, 30), "ferry": (60, 90)}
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
    transport: Transport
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


def day_windows(req: TripRequest, transport: Transport) -> list[Window]:
    """What each day has room for, given when the party arrives and leaves (2pm if unknown)."""
    two_pm = dt.time(14)
    after, before = BUFFERS[transport.mode]
    arrive = parse_local(transport.arrival, dt.datetime.combine(req.start_date, two_pm))
    leave = parse_local(transport.departure, dt.datetime.combine(req.end_date, two_pm))
    earliest = arrive + dt.timedelta(minutes=after)
    latest = leave - dt.timedelta(minutes=before)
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
    transport: list[Transport],
    stays: list[Stay],
    activities: list[Activity],
    essentials: int,
    keep_reserve: bool = True,
) -> Selection | None:
    """Best-rated combination whose total is within budget, or None if there isn't one."""
    pool = {f"A{i + 1}": a for i, a in enumerate(activities[:MAX_ACTIVITIES])}
    cache: dict[tuple, list] = {}

    def frontier_for(ride: Transport) -> list:
        windows = day_windows(req, ride)
        key = tuple((w.start, w.limit) for w in windows)
        if key not in cache:
            cache[key] = _activity_frontier(req, pool, windows)
        return cache[key]

    reserve = math.ceil(req.budget * RESERVE)
    for held_back in (reserve, 0) if keep_reserve else (0,):
        best = None
        for ride in transport:
            for stay in stays:
                fixed = ride.cost + stay_cost(req, stay) + essentials
                left = req.budget - held_back - fixed
                if left < 0:
                    continue
                frontier = frontier_for(ride)
                top = max(frontier[-1][1], 1)
                cost, value, ids = frontier[bisect_right(frontier, left, key=lambda s: s[0]) - 1]
                score = 3 * ride.quality + 4 * stay.quality + 30 * value / top
                rank = (score, -(fixed + cost))
                if best is None or rank > best[0]:
                    best = (rank, ride, stay, ids, cost)
        if best:
            _, ride, stay, ids, cost = best
            fixed_and_activities = ride.cost + stay_cost(req, stay) + essentials + cost
            return Selection(
                ride,
                stay,
                {k: pool[k] for k in ids},
                {
                    "transport": ride.cost,
                    "stay": stay_cost(req, stay),
                    "activities": cost,
                    "essentials": essentials,
                },
                used_reserve=fixed_and_activities > req.budget - reserve,
            )
    return None


def cheapest(req: TripRequest, transport: list[Transport], stays: list[Stay], essentials: int) -> dict[str, int]:
    return {
        "transport": min(t.cost for t in transport),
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
    windows = {w.date.isoformat(): w for w in day_windows(req, sel.transport)}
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
                problems.append(f"{day.date}: {item.activity_id} starts before {clock(min(w.start, 1439))}, too soon after arriving")
            if busy_until > w.limit and w.limit < DAY_END:
                problems.append(f"{day.date}: {item.activity_id} ends after {clock(max(w.limit, 0))}, too close to the journey home")
            elif busy_until > 24 * 60:
                problems.append(f"{day.date}: {item.activity_id} runs past midnight")
    for key in sel.activities:
        if seen.count(key) != 1:
            problems.append(f"{key} must appear exactly once, found {seen.count(key)}")
    return problems


def _add_journeys(days: list[ItineraryDay], req: TripRequest, ride: Transport) -> None:
    """Put the arrival and the journey home on the schedule, when their times are known."""
    unknown = dt.datetime.min
    arrive, leave = parse_local(ride.arrival, unknown), parse_local(ride.departure, unknown)
    by_date = {d.date: d.items for d in days}
    if unknown in (arrive, leave) or arrive >= leave:
        return

    def item(at: dt.datetime, title: str) -> ItineraryItem:
        return ItineraryItem(start=f"{at:%H:%M}", title=title, detail=f"{ride.operator}. {ride.summary.rstrip('.')}.", activity_id=None)

    if (items := by_date.get(arrive.date().isoformat())) is not None:
        items.insert(0, item(arrive, f"Arrive in {req.destination}"))
    if (items := by_date.get(leave.date().isoformat())) is not None:
        items.append(item(leave, f"Head home to {req.origin}"))


def basic_itinerary(req: TripRequest, sel: Selection) -> Itinerary:
    """A valid schedule built by rule. Demo mode uses it, and it is the fallback for a bad model schedule."""
    windows = day_windows(req, sel.transport)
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
    _add_journeys(days, req, sel.transport)
    return Itinerary(
        overview=f"{req.nights} nights in {req.destination}, staying at {sel.stay.name}.",
        days=days,
        tips=["Prices move. Recheck the transport and the stay before you book either."],
    )
