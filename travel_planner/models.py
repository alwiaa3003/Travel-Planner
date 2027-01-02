"""Everything the agents and the orchestrator pass to each other."""

from __future__ import annotations

import datetime as dt
import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Pace = Literal["relaxed", "balanced", "packed"]
Mode = Literal["flight", "train", "bus", "car", "ferry"]
TimeOfDay = Literal["morning", "afternoon", "evening", "any"]


class TripRequest(BaseModel):
    origin: str = Field(min_length=2, max_length=80)
    destination: str = Field(min_length=2, max_length=80)
    start_date: dt.date
    end_date: dt.date
    travelers: int = Field(ge=1, le=9)
    budget: int = Field(gt=0, le=100_000_000, description="Total for the whole party")
    currency: Literal["USD", "EUR", "GBP", "INR", "AUD", "CAD", "JPY", "SGD", "AED", "IDR"] = "USD"
    interests: list[str] = Field(default_factory=list, max_length=12)
    transport: list[Mode] = Field(default_factory=list, max_length=5, description="Ways to travel; empty means any")
    pace: Pace = "balanced"
    notes: str = Field(default="", max_length=1000)

    @field_validator("origin", "destination")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("enter a city")
        return v

    @model_validator(mode="after")
    def _dates(self) -> "TripRequest":
        if not 1 <= self.nights <= 21:
            raise ValueError("trips must be between 1 and 21 nights")
        return self

    @property
    def nights(self) -> int:
        return (self.end_date - self.start_date).days

    @property
    def dates(self) -> list[dt.date]:
        return [self.start_date + dt.timedelta(days=i) for i in range(self.nights + 1)]


# ---------------------------------------------------------------- agent outputs
# These become JSON schemas for Claude, so descriptions are part of the prompt.


class BudgetPlan(BaseModel):
    transport_share: float = Field(ge=0, description="Relative weight for getting there and back")
    stay_share: float = Field(ge=0, description="Relative weight for accommodation")
    activities_share: float = Field(ge=0, description="Relative weight for activities")
    daily_essentials_per_person: float = Field(
        gt=0, description="Realistic meals plus local transport, per person per day, in the trip currency"
    )
    rationale: str = Field(description="One or two sentences")


class Transport(BaseModel):
    """One way of getting there and back."""

    mode: Mode
    operator: str = Field(description="Airline, railway, bus or ferry company; for a car, 'Own car' or the rental company")
    summary: str = Field(description="Route, changes or stops, and rough duration, both directions")
    total_price: float = Field(
        ge=0,
        description="Round trip for the WHOLE party, in the trip currency. For a car: fuel, tolls, parking and any rental",
    )
    arrival: str | None = Field(
        description="Local arrival at the destination, YYYY-MM-DDTHH:MM, or null if unknown"
    )
    departure: str | None = Field(
        description="Local departure of the journey home, YYYY-MM-DDTHH:MM, or null if unknown"
    )
    quality: int = Field(ge=1, le=10, description="Convenience and comfort, 10 is best")
    why: str = Field(description="One sentence")
    source_url: str | None = Field(description="Page the price came from, or null")

    @property
    def cost(self) -> int:
        return math.ceil(self.total_price)


class Stay(BaseModel):
    name: str
    area: str
    nightly_price: float = Field(
        ge=0, description="Per night for the WHOLE party (all rooms, taxes included), in the trip currency"
    )
    quality: int = Field(ge=1, le=10, description="Comfort, location and reviews, 10 is best")
    why: str = Field(description="One sentence")
    source_url: str | None = Field(description="Page the price came from, or null")


class Activity(BaseModel):
    name: str
    area: str
    category: str
    price_per_person: float = Field(ge=0, description="In the trip currency, 0 if free")
    duration_hours: float = Field(gt=0, le=12)
    best_time: TimeOfDay
    quality: int = Field(ge=1, le=10, description="Fit with the travellers' interests, 10 is best")
    why: str = Field(description="One sentence")
    source_url: str | None = Field(description="Page the price came from, or null")


class TransportOptions(BaseModel):
    options: list[Transport]


class StayOptions(BaseModel):
    options: list[Stay]


class ActivityOptions(BaseModel):
    options: list[Activity]


class ItineraryItem(BaseModel):
    start: str = Field(description="24h local time, HH:MM")
    title: str
    detail: str = Field(description="One practical sentence")
    activity_id: str | None = Field(
        description="Id of the booked activity this is, or null for meals, transfers and free time"
    )


class ItineraryDay(BaseModel):
    date: str = Field(description="YYYY-MM-DD")
    theme: str = Field(description="Short title for the day")
    items: list[ItineraryItem]


class Itinerary(BaseModel):
    overview: str = Field(description="Two sentences at most")
    days: list[ItineraryDay]
    tips: list[str] = Field(description="Up to four practical tips")
