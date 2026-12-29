"""Web server: serves the page and streams planning progress as newline-delimited JSON."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse

from .claude_agents import AgentError, ClaudeAgents
from .demo_agents import DemoAgents
from .models import TripRequest
from .orchestrator import plan_trip

log = logging.getLogger("travel_planner")
app = FastAPI(title="Travel planner")
STATIC = Path(__file__).parent / "static"


class PlanRequest(TripRequest):
    mode: Literal["live", "demo"] = "demo"


def has_credentials() -> bool:
    names = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID")
    return any(os.environ.get(n) for n in names) or (Path.home() / ".config" / "anthropic").is_dir()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config() -> dict:
    return {"live_ready": has_credentials()}


@app.post("/api/plan")
async def plan(req: PlanRequest) -> StreamingResponse:
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def work() -> None:
        try:
            agents = ClaudeAgents() if req.mode == "live" else DemoAgents()
            trip = TripRequest(**req.model_dump(exclude={"mode"}))
            await queue.put({"type": "result", "plan": await plan_trip(trip, agents, queue.put)})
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
