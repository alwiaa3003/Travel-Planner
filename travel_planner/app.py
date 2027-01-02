"""Web server: serves the page and streams planning progress as newline-delimited JSON."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .claude_agents import ClaudeAgents
from .claude_code import AgentError, plan_ready
from .demo_agents import DemoAgents
from .budget import MAX_ACTIVITIES
from .models import Activity, Stay, Transport, TripRequest
from .orchestrator import plan_trip, swap

log = logging.getLogger("travel_planner")
app = FastAPI(title="Travel planner")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class PlanRequest(TripRequest):
    mode: Literal["live", "demo"] = "demo"


class SwapRequest(BaseModel):
    """A finished plan's own options, with the traveller's picks first."""

    request: TripRequest
    mode: Literal["live", "demo"]
    transport: list[Transport] = Field(min_length=1, max_length=60)
    stays: list[Stay] = Field(min_length=1, max_length=60)
    wanted: list[Activity] = Field(max_length=MAX_ACTIVITIES)
    spare: list[Activity] = Field(max_length=60)
    essentials: int = Field(ge=0)
    rationale: str
    strict: bool = Field(description="Refuse the swap rather than drop an activity")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
async def config() -> dict:
    return {"live_ready": await plan_ready()}


@app.post("/api/plan")
async def plan(req: PlanRequest) -> StreamingResponse:
    trip = TripRequest(**req.model_dump(exclude={"mode"}))
    return _stream(req.mode, lambda agents, emit: plan_trip(trip, agents, emit))


@app.post("/api/swap")
async def swap_option(req: SwapRequest) -> StreamingResponse:
    return _stream(req.mode, lambda agents, emit: swap(
        req.request, agents, emit, req.transport, req.stays, req.wanted, req.spare, req.essentials, req.rationale, req.strict,
    ))


def _stream(mode: str, job) -> StreamingResponse:
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def work() -> None:
        try:
            if mode == "live" and not await plan_ready():
                raise AgentError("Live research needs Claude Code signed in with a paid Claude plan. Demo mode works without it.")
            agents = ClaudeAgents() if mode == "live" else DemoAgents()
            await queue.put({"type": "result", "plan": await job(agents, queue.put)})
        except AgentError as e:
            await queue.put({"type": "error", "message": str(e)})
        except Exception:
            log.exception("planning failed")
            await queue.put({"type": "error", "message": "Planning stopped unexpectedly. The server log has the details."})
        finally:
            await queue.put(None)

    async def events():
        task = asyncio.create_task(work())
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            task.cancel()  # the browser went away: stop spending

    return StreamingResponse(events(), media_type="application/x-ndjson")
