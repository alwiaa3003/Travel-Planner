"""Offline stand-ins for the Claude agents. Invented sample data: never real prices or real businesses."""

from __future__ import annotations

import asyncio
import datetime as dt
import math
import random

from .budget import basic_itinerary
from .models import Activity, BudgetPlan, Itinerary, Stay, Transport, TripRequest

# Rough scale only, so sample numbers look sensible in each currency.
SCALE = {"USD": 1, "EUR": 0.9, "GBP": 0.8, "INR": 85, "AUD": 1.5, "CAD": 1.4, "JPY": 150, "SGD": 1.3, "AED": 3.7, "IDR": 16000}

ACTIVITIES = [
    # name, area, category, USD per person, hours, time, interests
    ("Old town walking tour", "Old town", "culture", 0, 2.5, "morning", {"culture", "history", "architecture"}),
    ("Main museum visit", "Museum quarter", "culture", 18, 3, "morning", {"culture", "art", "history"}),
    ("Street food tasting", "Market district", "food", 32, 2.5, "evening", {"food", "nightlife"}),
    ("Hands-on cooking class", "Market district", "food", 65, 3.5, "afternoon", {"food"}),
    ("Hilltop viewpoint at sunset", "North hills", "nature", 0, 2, "evening", {"nature", "photography"}),
    ("Guided countryside day trip", "Outside the city", "nature", 85, 8, "morning", {"nature", "adventure", "photography"}),
    ("Bike tour along the water", "Waterfront", "adventure", 35, 3, "afternoon", {"adventure", "nature"}),
    ("Live music night", "Arts district", "nightlife", 28, 2.5, "evening", {"nightlife", "art"}),
    ("Botanical garden", "South park", "nature", 8, 2, "afternoon", {"nature", "family", "photography"}),
    ("Craft and vintage shopping", "Arts district", "shopping", 0, 2, "afternoon", {"shopping", "art"}),
    ("Boat cruise", "Waterfront", "relaxation", 40, 1.5, "afternoon", {"relaxation", "family", "photography"}),
    ("Spa afternoon", "Centre", "relaxation", 70, 3, "afternoon", {"relaxation"}),
    ("Landmark and rooftop entry", "Centre", "culture", 25, 1.5, "any", {"architecture", "history", "family", "photography"}),
]


RIDES = {
    # name, how, price factor, quality, arrival hour, departure hour, why
    "flight": [
        ("Sample Saver Air", "one long stop", 0.8, 5, 18, 10, "Low fare for a longer journey."),
        ("Sample Standard Air", "one short stop", 1.0, 7, 13, 16, "Reasonable hours at a middling price."),
        ("Sample Direct Air", "nonstop", 1.35, 9, 10, 19, "Nonstop, and it gives you the most time there."),
    ],
    "train": [
        ("Sample Rail", "one change", 0.55, 6, 15, 14, "Comfortable, and it runs centre to centre."),
        ("Sample Express Rail", "direct", 0.85, 8, 12, 17, "Fast and direct, with room to move around."),
    ],
    "bus": [("Sample Coach", "direct", 0.35, 4, 19, 9, "The cheapest seat, for a long ride.")],
    "car": [("Own car", "driving", 0.6, 6, 14, 15, "Leave when you like and stop on the way.")],
    "ferry": [("Sample Ferries", "direct sailing", 0.5, 6, 16, 12, "Slow and scenic.")],
}


class DemoAgents:
    live = False

    def __init__(self, delay: float = 0.7):
        self.delay = delay

    def _setup(self, req: TripRequest) -> tuple[random.Random, float]:
        return random.Random(f"{req.origin}|{req.destination}".lower()), SCALE[req.currency]

    async def _pause(self) -> None:
        await asyncio.sleep(self.delay)

    async def budget(self, req: TripRequest, note) -> BudgetPlan:
        await self._pause()
        rng, fx = self._setup(req)
        return BudgetPlan(
            transport_share=0.42, stay_share=0.38, activities_share=0.20,
            daily_essentials_per_person=rng.randint(28, 45) * fx,
            rationale="Transport and beds are the fixed costs, so they are covered first and activities get what is left.",
        )

    async def transport(self, req: TripRequest, target: int, rejected: list[Transport], note) -> list[Transport]:
        await note("Comparing sample fares")
        await self._pause()
        rng, fx = self._setup(req)
        base = rng.randint(190, 620) * fx
        modes = req.transport or ["flight", "train", "bus", "car"]

        def option(mode, name, how, factor, quality, arrive, leave, why):
            # A car costs the same however many people are in it; tickets are per person.
            units = math.ceil(req.travelers / 5) * 2 if mode == "car" else req.travelers
            return Transport(
                mode=mode, operator=name, summary=f"{req.origin} to {req.destination} and back, {how}",
                total_price=base * factor * units, quality=quality, why=why, source_url=None,
                arrival=dt.datetime.combine(req.start_date, dt.time(arrive)).isoformat(timespec="minutes"),
                departure=dt.datetime.combine(req.end_date, dt.time(leave)).isoformat(timespec="minutes"),
            )

        if rejected:
            mode = min(modes, key=lambda m: RIDES[m][0][2])
            return [option(mode, "Sample Basic", "slowest route", RIDES[mode][0][2] * 0.7, 3, 21, 8, "Cheapest way there, awkward hours.")]
        return [option(mode, *ride) for mode in modes for ride in RIDES[mode]]

    async def stays(self, req: TripRequest, target: int, rejected: list[Stay], note) -> list[Stay]:
        await note("Comparing sample room rates")
        await self._pause()
        rng, fx = self._setup(req)
        rng.random()
        rooms = math.ceil(req.travelers / 2)
        base = rng.randint(80, 150) * fx

        def option(name, area, factor, quality, why):
            return Stay(name=name, area=area, nightly_price=base * factor * rooms, quality=quality, why=why, source_url=None)

        if rejected:
            return [option("Sample hostel, private room", "Near the station", 0.35, 4, "Basic and clean, shared bathroom.")]
        return [
            option("Sample guesthouse", "Residential side", 0.6, 6, "Simple rooms a short ride from the centre."),
            option("Sample city hotel", "Centre", 1.0, 8, "Walkable to most of the plan."),
            option("Sample boutique hotel", "Old town", 1.7, 9, "The most comfortable, on the best streets."),
        ]

    async def activities(self, req: TripRequest, target: int, note) -> list[Activity]:
        await note("Matching sample activities to interests")
        await self._pause()
        _, fx = self._setup(req)
        wanted = {i.lower() for i in req.interests}
        return [
            Activity(
                name=name, area=area, category=category, price_per_person=price * fx, duration_hours=hours, best_time=when,
                quality=min(10, 5 + 3 * len(wanted & tags)),
                why=f"Matches your interest in {' and '.join(sorted(wanted & tags))}." if wanted & tags else "A good all-rounder.",
                source_url=None,
            )
            for name, area, category, price, hours, when, tags in ACTIVITIES
        ]

    async def itinerary(self, req: TripRequest, sel, problems: list[str], note) -> Itinerary:
        await self._pause()
        return basic_itinerary(req, sel)
