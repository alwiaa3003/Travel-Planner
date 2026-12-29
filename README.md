# Multi-agent travel planner

Five agents plan a trip together, and the total never goes over your budget.

| Agent | Job |
|---|---|
| Budget | Splits the money, estimates food and local transport, sets targets |
| Flights | Finds round trips at several price levels |
| Stays | Finds places to sleep at several price levels |
| Activities | Finds things to do that match your interests |
| Itinerary | Turns the chosen options into a day-by-day schedule |

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m travel_planner
```

Open http://127.0.0.1:8000. Python 3.10 or newer.

**Demo** needs no account. Its prices and businesses are invented.

**Live research** uses Claude with web search. Sign in before starting the server:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Each live plan costs API credit for five or more Claude calls plus web searches.

## How it works

1. The budget agent sets a target for each category.
2. Flights, stays and activities are researched at the same time.
3. Code compares every flight and stay pair, adds the best activities that fit the money and the calendar,
   and keeps the best-rated plan. It holds back 5% unless only the full budget works.
4. If nothing fits, the flight and stay agents are sent back for cheaper options, up to twice. If it still
   doesn't fit, you get the shortfall instead of a plan that breaks the budget.
5. The itinerary agent writes the schedule. Code checks that every activity appears once, nothing overlaps,
   and nothing clashes with the flights. After two failed drafts, a rule-based schedule is used.

## Limits

- It plans; it does not book. Live prices come from web pages, and some are estimates (marked as such), so
  recheck them before paying. The budget guarantee applies to the quoted prices.
- The server has no login and listens only on your own machine. Add authentication before exposing it, since
  anyone who can reach it can spend your API credit.
- Claude Opus 5.6 requires 30-day data retention on your API organization. Change `MODEL` in
  `travel_planner/claude_agents.py` to use another model.

## Tests

```bash
pip install pytest httpx && python -m pytest
```
