"""Runs Claude Code, signed in with the user's own Claude plan. Never uses an API key or paid extra usage."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import shutil
import tempfile
from collections.abc import AsyncIterator
from typing import Any

log = logging.getLogger("travel_planner")

MODEL = "sonnet"  # an alias for the latest Sonnet; "opus" uses up a plan's limits faster
EFFORT = "medium"
TIMEOUT = 8 * 60  # seconds for one agent
LINE_LIMIT = 32 * 1024 * 1024  # search results arrive as single long lines


class AgentError(RuntimeError):
    """An agent could not produce a usable answer. The message is safe to show."""


def _command() -> str | None:
    path = shutil.which("claude")
    # The old npm install is a .cmd wrapper, which mangles quoted arguments.
    return None if path and path.lower().endswith((".cmd", ".bat")) else path


def _environment() -> dict[str, str]:
    """This process's environment, minus anything that would bill an API account instead of the plan."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))}


async def plan_ready() -> bool:
    """Whether Claude Code is installed and signed in with a paid Claude plan."""
    command = _command()
    if not command:
        return False
    process = await asyncio.create_subprocess_exec(
        command, "auth", "status", env=_environment(),
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), 30)
        status = json.loads(output)
    except (asyncio.TimeoutError, ValueError):
        return False
    finally:
        await _end(process)
    return bool(
        status.get("loggedIn")
        and status.get("authMethod") == "claude.ai"
        and status.get("subscriptionType") not in (None, "", "free")
    )


async def stream(system: str, prompt: str, schema: dict[str, Any], search: bool) -> AsyncIterator[dict[str, Any]]:
    """One non-interactive Claude Code run, as its stream of events."""
    command = _command()
    if not command:
        raise AgentError("Claude Code was not found. Install it and sign in, or use demo mode.")
    tools = "WebSearch" if search else ""
    arguments = [
        "-p", "--output-format", "stream-json", "--verbose",
        "--model", MODEL, "--effort", EFFORT,
        "--system-prompt", system, "--json-schema", json.dumps(schema),
        # Web search is the only tool: no files, no commands, none of the user's own setup.
        "--tools", tools, "--allowedTools", tools, "--permission-prompts", "none",
        "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
    ]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, tempfile.TemporaryFile() as errors:
        process = await asyncio.create_subprocess_exec(
            command, *arguments, cwd=folder, env=_environment(), limit=LINE_LIMIT,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=errors,
        )
        try:
            # What the traveller typed goes in through stdin, never the command line.
            process.stdin.write(prompt.encode())
            await process.stdin.drain()
            process.stdin.close()
            async for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                yield event
            await process.wait()
        except (BrokenPipeError, ConnectionResetError):
            await process.wait()  # it exited early; the log below says why
        finally:
            failed = process.returncode  # None while it is still running, so ending it here is not logged
            await _end(process)  # also when the browser goes away: stop using up the plan
            if failed:
                errors.seek(0)
                log.warning("claude exited with %s: %s", failed, errors.read()[-2000:].decode(errors="replace"))


async def ask(system: str, prompt: str, schema: dict[str, Any], search: bool, on_search) -> Any:
    """Run Claude Code and return its structured answer, or None if it gave none."""
    try:
        return await asyncio.wait_for(_answer(system, prompt, schema, search, on_search), TIMEOUT)
    except asyncio.TimeoutError as e:
        raise AgentError("Claude took too long to answer. Try again.") from e


async def _answer(system: str, prompt: str, schema: dict[str, Any], search: bool, on_search) -> Any:
    events = stream(system, prompt, schema, search)
    try:
        async for event in events:
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                if event.get("apiKeySource") != "none":
                    raise AgentError("Claude Code is set to use an API key, which costs extra. Sign in with your Claude plan instead.")
            elif kind == "rate_limit_event":
                _check_limits(event.get("rate_limit_info") or {})
            elif kind == "assistant":
                for block in event["message"]["content"]:
                    if block.get("type") == "tool_use" and block.get("name") == "WebSearch" and block["input"].get("query"):
                        await on_search(block["input"]["query"])
            elif kind == "result":
                if event.get("is_error"):
                    log.warning("claude result: %s %s", event.get("subtype"), event.get("result"))
                    if event.get("subtype") == "error_max_structured_output_retries":
                        return None
                    raise AgentError(f"Claude Code stopped: {event.get('result') or event.get('subtype')}")
                return event.get("structured_output")
    finally:
        await events.aclose()
    raise AgentError("Claude Code stopped without an answer. The server log has the details.")


def _check_limits(info: dict[str, Any]) -> None:
    if info.get("isUsingOverage"):
        raise AgentError("Your Claude plan's limit is used up, and carrying on would use paid extra usage. The planner stopped.")
    if info.get("status") == "rejected":
        resets = info.get("resetsAt")
        when = f" It resets {dt.datetime.fromtimestamp(resets):%a %d %b at %H:%M}." if resets else ""
        raise AgentError(f"Your Claude plan's limit is used up.{when}")


async def _end(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await process.wait()
