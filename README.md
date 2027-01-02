# Multi-agent travel planner

Five agents plan a trip together, and the total never goes over your budget. Travel by plane, train, bus, car
or ferry: pick the ones you want, or let the planner compare them. The finished trip is drawn as a line map: each
day is a line, each thing to do is a stop.

| Agent | Job |
|---|---|
| Budget | Splits the money, estimates food and local transport, sets targets |
| Transport | Compares ways of getting there and back at several price levels |
| Stays | Finds places to sleep at several price levels |
| Activities | Finds things to do that match your interests |
| Itinerary | Turns the chosen options into a day-by-day schedule |

## Run it

Python 3.10 or newer.

```bash
# Windows
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m travel_planner

# macOS or Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m travel_planner
```

Open http://127.0.0.1:8000.

**Demo** needs no account. Its prices, routes and businesses are invented.

**Live research** uses Claude with web search, through your own Claude subscription. There is no API key.
[Install Claude Code](https://code.claude.com/docs/en/setup) with the native installer, then sign in once:

```bash
claude auth login
```

## What live research costs

Nothing beyond the Claude plan you already pay for. Each plan counts towards that plan's normal usage limits,
which you share with everything else you use Claude for.

- When the limit is used up, the planner stops and says when it resets.
- API keys in the environment are ignored, and the planner stops if Claude Code is set to use one.
- The planner stops if Claude Code reports paid extra usage. That report can arrive just after a request has
  started, so the real safeguard is to keep usage credits off at https://claude.ai/settings/usage.
- Without a paid plan, live research is unavailable. Demo mode keeps working.

Run it for yourself only. Anthropic doesn't allow an app to serve other people through your subscription, so
anyone else should run their own copy with their own sign-in.

## How it works

1. The budget agent sets a target for each category.
2. Transport, stays and activities are researched at the same time.
3. Code compares every transport and stay pair, adds the best activities that fit the money and the calendar,
   and keeps the best-rated plan. It holds back 5% unless only the full budget works.
4. If nothing fits, the transport and stay agents are sent back for cheaper options, up to twice. If it still
   doesn't fit, you get the shortfall instead of a plan that breaks the budget.
5. The itinerary agent writes the schedule. Code checks that every activity appears once, nothing overlaps,
   and nothing clashes with the journeys. After two failed drafts, a rule-based schedule is used.
6. You can then switch the transport or the stay, and swap or leave out any activity. Nothing is researched
   again, only the schedule is rewritten, and the budget still holds. In live mode this uses a little more of
   your Claude plan.

## Limits

- It plans; it does not book. Live prices come from web pages, and some are estimates (marked as such), so
  recheck them before paying. The budget guarantee applies to the quoted prices.
- The server has no login and listens only on your own machine. Don't expose it: anyone who can reach it can
  use up your Claude plan's limits.
- Live research uses Claude Sonnet. Change `MODEL` in `travel_planner/claude_code.py` to use another model.

## Tests

```bash
pip install pytest httpx && python -m pytest
```

The tests never call Claude.

## Credits

The page uses the [Overpass](https://github.com/RedHatOfficial/Overpass) typeface, included under the
[SIL Open Font License](travel_planner/static/overpass-OFL.txt).
