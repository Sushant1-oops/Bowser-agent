# WebPilot

Natural-language browser agent: LLM (OpenRouter / NVIDIA NIM / Groq) + LangGraph loop (plan -> observe -> decide -> act -> check) + Playwright MCP. A planner LLM call first turns the task into a minimal step plan; the executor may only collect the information those steps require (shown in the dashboard).

## Setup (Windows PowerShell)
Needs Python 3.12 and Node.js 18+.

```powershell
cd webpilot\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your LLM_API_KEY in .env
```

## Run
```powershell
python check_mcp.py                     # Phase 1: MCP connects, lists tools, opens a page
python run_cli.py "compare rohit sharma and virat kohli in odi cricket and give me your views who is best"
uvicorn app.main:app --port 8000        # dashboard at http://localhost:8000
```
Do not use `--reload` on Windows (breaks subprocess handling).

## Tests
```powershell
cd webpilot\backend
pytest tests
```

## Config
All limits and the model are in `.env` (see `.env.example`). `LLM_BASE_URL` + `LLM_MODEL` switch provider.
Benchmark-recommended primary: `nvidia/nemotron-3.5-lightning:free` on OpenRouter
(`https://openrouter.ai/api/v1`) - fastest and leanest (3 LLM calls + 1 action typical), but OpenRouter
free is capped at 20 req/min and 50/day without credits (1000/day with $10 credits); the daily cap is
shared across all `:free` models and resets 00:00 UTC. `LLM_FALLBACKS` chains
`nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA NIM) then `openai/gpt-oss-20b` (Groq), tried in order
when the current provider rate-limits or fails: `model@base_url[@KEY_ENV_VAR]`. NVIDIA free endpoints can
return transient 503/429 under rapid consecutive calls; `LLM_MAX_RETRIES=2` plus the fallback chain
absorbs them without losing the task. Groq free is ~1000 req/day but only 8K TPM.
`PLANNER=true` (default) enables the upfront plan plus bounded stall-recovery replans (max 2);
`PLANNER=false` runs the old planless loop. `TASK_TIMEOUT=420` gives heavy sites headroom.
`MAX_ACTIONS=20` and `MAX_RETRIES=3`: the retry budget must cover the recovery-mode turn (2 killed tasks
before it could fire), and the action budget must fit multi-record tasks (6-13 actions are legitimate).
Latency/token management: the executor may batch up to 3 independent tool calls per LLM response
(ref-using calls must be first); snapshots taken after `browser_find`/`browser_tabs list` are reused
instead of re-captured; plain `- text:` body nodes are dropped from the prompt snapshot (kept in
'Page text (extracted)' and modal regions); history/seen-page snippets are size-capped to keep prompts lean.
If `--browser chromium` is rejected by Playwright MCP, set `MCP_BROWSER=chrome` or leave it empty.

## Benchmark report (2026-12-06)

### Model selection (direct API probes)
| Model | Provider | Latency | Verdict |
|---|---|---|---|
| `nvidia/nemotron-3.5-lightning:free` | OpenRouter | 0.7-1.4 s/call | Primary - fastest, best action economy |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | NVIDIA NIM | 7-11 s/call inside the agent | Fallback - most capable; LLM time is 60-85% of wall time |
| `minimax-m3.1-flash` | NVIDIA NIM | 17.4 s/call, tool-call timeout | Rejected |
| `particle-1:free` | OpenRouter | 429 (saturated) | Rejected |

Phase-1 A/B on 4 identical tasks: lightning finished every task with 3 LLM calls + 1 action (17-25 s);
nemotron-super needed 3-6 calls (16-49 s). Fewer LLM calls beats faster browser actions.

### 20-task end-to-end suite: 19/20 completed
| # | Task | Model | Wall (s) | LLM calls | Actions |
|---|---|---|---|---|---|
| t01 | Weather in Delhi | lightning | 17.0 | 3 | 1 |
| t02 | Top 5 cricket news | nemotron | 65.4 | 10 | 8 |
| t03 | India matches till 31 Dec 2026 | nemotron | 121.5 | 8 | 6 |
| t04 | Last Formula 1 winner | lightning | 24.2 | 3 | 1 |
| t05 | EUR to GBP rate | lightning | 26.4 | 3 | 1 |
| t06 | Tallest building in the world | lightning | 47.7 | 9 | 7 |
| t07 | Current NVIDIA CEO | nemotron | 94.4 | 16 | 13 |
| t08 | Inception synopsis | nemotron | 102.3 | 11 | 9 |
| t09 | Python 3.13 release-note feature | nemotron | 11.1 | 3 | 1 |
| t10 | Infosys stock price (NSE) | nemotron | 16.2 | 4 | 2 |
| t11 | Weather in Mumbai | nemotron | 22.3 | 3 | 1 |
| t12 | BBC top headline | nemotron | 30.9 | 3 | 1 |
| t13 | Premier League leader | nemotron | 22.9 | 4 | 2 |
| t14 | Current time in Tokyo | nemotron | 19.1 | 4 | 2 |
| t15 | Gold price per gram (INR) | nemotron | 26.3 | 3 | 1 |
| t16 | Nobel Peace Prize 2026 | nemotron | 15.7 | 3 | 1 |
| t17 | RRR IMDb rating | nemotron | 12.9 | 4 | 2 |
| t18 | Brazil population | nemotron | 21.6 | 5 | 3 |
| t19 | ISRO next scheduled launch | nemotron | - | - | - |
| t20 | Cricbuzz top story | nemotron | 22.2 | 8 | 7 |

First pass: 15/20. Rerunning the 5 failures after the hardening below: 19/20. 8 of 20 tasks finished in
the ideal shape (3-4 LLM calls, 1-2 actions, under 31 s). t19 (isro.gov.in) is the only failure: a
Hindi-first language gate plus repeated 15 s click timeouts - site-specific, not a pipeline defect.

### Failure analysis -> pipeline hardening
- Blocked-site thrash: `chrome-error://chromewebdata` / `ERR_*` navigations are marked as failures with a
  do-not-retry hint, routing the agent to Google snippets or another source.
- Tool loops: a nudge is injected at 3 consecutive same-tool calls (`browser_find` -> finish now;
  `browser_navigate` -> commit to one source page).
- Recovery mode: a partial answer from evidence already collected beats a failure.
- URL-as-click-target: a `browser_click` whose target is a URL or Google SERP breadcrumb is executed as
  `browser_navigate` in the same turn instead of failing.
- Prompt visibility: the newest action's history summary stays untruncated so URLs/titles the agent just
  captured remain readable (fixes `browser_tabs list` repeat loops).
