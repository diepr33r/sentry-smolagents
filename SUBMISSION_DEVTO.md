---
title: 'Building Native Sentry Tracing for Hugging Face smolagents — and Putting the "30% Fewer Steps" Claim on Trial'
published: true
tags: devchallenge, sentrychallenge, ai, python
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

I built a native Sentry AI Agent Monitoring integration for Hugging Face smolagents because `sentry-sdk` did not support it out of the box. Once full span trees were flowing, I ran 133 real-API benchmark turns across three Groq open-weight models to test Hugging Face's headline claim that CodeAgent needs roughly 30% fewer steps than JSON tool calling. The traces revealed two surprises: first, most baseline failures came from five concrete integration and behavior bugs rather than weak models; second, the 30%-fewer-steps advantage holds decisively on a sequential tool caller (gpt-oss-120b, -56.1% steps) and breaks down completely on a native parallel tool caller (qwen3.8-27b).

> **Summary:** Across **44 exact V1↔V2 matched pairs**, five trace-driven V2 fixes lifted pass rate from **22.7% → 77.3% (+54.6pp)** (75.0%, or 42/56, across all clean V2 turns), cut **Wasted Tokens from 62.6% → 18.3%**, reduced **Tokens/PASS by -60.9%** (23,529 → 9,189), and lowered estimated cost per pass by **-55.8%** ($78.47 → $34.66 per 10K passes). Across **24 controlled same-model V2 pairs**, CodeAgent cut steps by -56.1% (p = 0.001) on gpt-oss-120b, whereas qwen3.8-27b reached step parity (2.10 vs 2.00, p = 1.0) with CodeAgent using +23.3% more tokens than ToolCallingAgent (equivalently, ToolCallingAgent saved 18.9% tokens, p = 0.0215).

> **Quick Links:**
> - **Key Traces:** Sequential vs Code (B05 120b: ee769218 1 step / 3.4K tok vs 28caf626 5 steps / 14.2K tok) · Parallel Fan-Out (B02 Qwen: b69c0550 4 concurrent tools in 2.83s) · V1→V2 Rescue (A03: 8b598cba → 46e81967, -85.4% tok)
> - **Jump to Live Demo Run (2:16):** [YouTube Walkthrough @ 2m16s](https://www.youtube.com/watch?v=Kvhip8Z3GfI&t=136s)
> - **Offline Local Test:** `git clone https://github.com/diepr33r/sentry-smolagents` → `pip install -e .` → `pytest -v` (22/22 pass offline without `.env`)

---

## What I Built

Hugging Face's [smolagents](https://github.com/huggingface/smolagents) README makes a well-known architectural claim — originating from the **CodeAct (Wang et al., 2024)** paper it cites — that `CodeAgent` uses roughly 30% fewer steps (and therefore roughly 30% fewer LLM calls) than JSON-based `ToolCallingAgent` by executing Python in a sandbox. To test that claim under realistic API conditions, I measured steps (the original claim) alongside tokens, latency, and estimated cost.

In `sentry-sdk` 3.1.0, Sentry provides native AI Agent Monitoring for LangChain, LangGraph, OpenAI Agents, Pydantic AI, LiteLLM, and Google GenAI, but no integration for smolagents. (`sentry-sdk` 3.1.0 does ship `HuggingfaceHubIntegration`, which traces `InferenceClient` HTTP calls, but it does not trace smolagents's multi-step agent loop, `LocalPythonExecutor`, or nested tool calls.) Enabling Sentry alongside `OpenAIServerModel` only produced flat, disconnected `gen_ai.chat` spans — no `gen_ai.invoke_agent` root, no `python_interpreter` span, no child tool spans inside sandboxed Python, and duplicate `gen_ai.chat` spans whenever `OpenAIIntegration` auto-activated.

So I built **`sentry-smolagents` (v0.2.1)**:
1. **`SmolagentsIntegration`:** Drop-in Sentry AI Agent Tracing for CodeAgent and ToolCallingAgent (pinned to `sentry-sdk>=3.1.0,<4.0.0` and `smolagents>=1.26.0,<2.0.0`, privacy-by-default when `data_collection` and `send_default_pii` are omitted).
2. **Zero-Mock Real-API Benchmark Suite:** A 40-turn suite (28 single-turn tasks plus 4 three-turn conversations) across 5 zero-key live data sources — PyPI JSON API, npm Registry + Downloads API, Open-Meteo Forecast API, Hacker News Firebase API, and a real messy CSV (`data/oss_packages_audit.csv` with N/A cells, blanks, commas, and "12.5k" suffixes) — scored by a deterministic ground-truth evaluator with zero LLM-as-a-judge. I executed a 24-turn core subset across 3 open-weight Groq models (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) for **133 clean live-API turns** (77 V1 + 56 V2). Specifically, `v1.0-baseline` recorded 80 raw turns — 77 clean turns plus 3 account-level Groq 24h daily-quota (TPD) rows isolated into `results/v1.0-baseline/tpd_skipped.jsonl` with zero benchmark errors dropped — while `v2.0-optimized` recorded 56 clean turns because a TPD fail-fast guard halted the batch before starting new turns once the daily quota hit (zero errors dropped).
3. **Interactive FastAPI Web Demo UI (`scripts/run_web_demo.py`):** Side-by-side V1 vs V2 Live Playground with clickable **Open in Sentry ↗** links per Trace ID and a Benchmark Analytics tab reading directly from `results/`.

### 10-Line Quickstart

```python
import os, sentry_sdk
from smolagents import CodeAgent, OpenAIServerModel
from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    integrations=[SmolagentsIntegration()],
)
model = OpenAIServerModel("openai/gpt-oss-120b", api_base="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"])
agent = CodeAgent(tools=[], model=model, name="pypi_auditor")
with smolagents_trace_context(conversation_id="demo-session-01"):
    agent.run("Compare release counts of sentry-sdk and httpx.")
```

---

## Demo

{% embed https://www.youtube.com/watch?v=Kvhip8Z3GfI %}

{% embed https://github.com/diepr33r/sentry-smolagents %}

![Live FastAPI Web Demo UI showing Playground and Benchmark Analytics tabs](docs/screenshots/10_web_demo_ui.png)

- **GitHub Repository (MIT, Release v0.2.1):** https://github.com/diepr33r/sentry-smolagents
- **Demo Video (2m58s, live run @ 2:16):** https://www.youtube.com/watch?v=Kvhip8Z3GfI
- **Run Locally (Zero `.env` Needed for Tests & Analytics):**
  - **macOS / Linux:** `python3 -m venv .venv && source .venv/bin/activate && pip install -e . && pytest -v && python scripts/run_web_demo.py`
  - **Windows PowerShell:** `python -m venv .venv; .venv\Scripts\python.exe -m pip install -e .; .venv\Scripts\python.exe -m pytest -v; .venv\Scripts\python.exe scripts\run_web_demo.py` → http://127.0.0.1:8000

---

## How I Traced My Agent with Sentry

`SmolagentsIntegration` emits a 3-level Sentry GenAI span tree without disrupting smolagents's retry loop or double-counting tokens:

- **Hierarchy:** `gen_ai.invoke_agent` → `gen_ai.chat` + `gen_ai.execute_tool` (`python_interpreter`) → nested `gen_ai.execute_tool` calls (propagated cleanly across Windows `LocalPythonExecutor` timeout worker threads via segment-indexed context registries).
- **Zero Duplicate Chat Spans:** Model generation runs inside Sentry SDK 3.1.0's `_AgentFrameworkChatGenerationContext`, suppressing overlapping `OpenAIIntegration` chat spans while preserving standalone OpenAI client tracing outside smolagents (`sentry.origin = auto.ai.smolagents`, verified across all 133 runs).
- **No Token Double-Counting:** Standard `gen_ai.usage.*` stays strictly on child `gen_ai.chat` spans; per-turn rollups (`turn_steps`, `tool_error_count`, `interpreter_error_count`, `routed_by`, `v2_max_tokens`) live under `smolagents.*`.
- **Why Native Sentry Tracing Instead of OpenInference OpenTelemetry?** Although Sentry supports direct OTLP ingestion, OpenInference emits `openinference.*` / `llm.*` semantic conventions rather than the native `gen_ai.*` schema required to populate Sentry's AI Agents Overview, Model Details, Tool Details, and Conversations views. `SmolagentsIntegration()` speaks Sentry's native `gen_ai.*` contract directly, deduplicates `OpenAIIntegration` automatically, and links handled sandbox exceptions straight into Sentry Issues in one line.

---

## What the Traces Showed

### How the Agent Performs

In `v1.0-baseline` (77 clean turns flushed to Sentry), Sentry's AI Agents Overview, Model Details, and Tool Details dashboards surfaced an immediate reliability collapse: **64.9% of turns (50/77) crashed**, only **22.1% (17/77) passed**, and **55.3% of all tokens (230,667 / 417,131) were burned on failed runs** — costing 24,537 tokens per passing task and an estimated $0.00934/PASS ($93.39 per 10,000 passes; $0.0807 wasted out of $0.1588 total modeled spend).

<details>
<summary>Expand full v1.0-baseline breakdown across all 6 model × agent combinations (77 turns)</summary>

| Model | Agent | Clean Turns | Pass Rate | Error Runs | P50 / P95 (s) | Avg Tokens / Turn | Avg Steps |
|---|---|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 24 | 8/24 (33.3%) | 9 | 21.62 / 97.54 | 8,513.0 | 2.58 |
| openai/gpt-oss-120b | ToolCallingAgent | 6 | 0/6 (0.0%) | 6 | 26.37 / 47.22 | 2,149.2 | 2.00 |
| qwen/qwen3.8-27b | CodeAgent | 24 | 7/24 (29.2%) | 17 | 6.35 / 84.88 | 4,230.0 | 1.79 |
| qwen/qwen3.8-27b | ToolCallingAgent | 15 | 2/15 (13.3%) | 10 | 49.24 / 165.34 | 4,785.9 | 2.07 |
| openai/gpt-oss-20b | CodeAgent | 4 | 0/4 (0.0%) | 4 | 4.10 / 8.40 | 0.0 | 1.00 |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 0/4 (0.0%) | 4 | 42.51 / 101.96 | 6,654.0 | 2.75 |

</details>

![Sentry AI Agents Overview showing total runs, latency, token usage, and estimated cost](docs/screenshots/01_sentry_ai_agents_overview.png)

Across the initial 24h project window (screenshots 01–03), Sentry tracked 317 LLM calls, 746,400 total tokens (including 150,272 cached input tokens and 23.1K reasoning output tokens), 432 tool calls, and $0.263 Sentry-estimated cost *(modeled from Sentry's effective per-1M token catalog rates — $0.24/$0.60 for gpt-oss-120b, $0.50/$1.80 for qwen3.8-27b, $0.15/$0.50 for gpt-oss-20b — not billed Groq free-tier spend)*. Model Details surfaced gpt-oss-120b's heavy reasoning-token overhead (910.8 output tokens/turn), while Tool Details separated `python_interpreter` duration from external HTTP calls.

![Sentry AI Agents Model Details comparing gpt-oss-120b, qwen3.8-27b, and gpt-oss-20b](docs/screenshots/02_sentry_models_details.png)

![Sentry AI Agents Tool Details showing python_interpreter and API tool latency and error rates](docs/screenshots/03_sentry_tools_details.png)

When CodeAgent avoided provider bottlenecks, Sentry's 3-level waterfall illustrated its execution model clearly: on task B01 (5 PyPI packages), gpt-oss-120b CodeAgent (trace fe91c62065484d65aa1d33607e5bee38) completed in 1 step, 3,197 tokens, and 15.42s (PASS) by looping over all 5 PyPI calls inside a single `python_interpreter` span.

![Nested 3-level CodeAgent trace waterfall on B01 showing python_interpreter and 5 PyPI child spans](docs/screenshots/04_trace_b01_codeagent_waterfall.png)

### What Went Wrong

Sentry spans separated the `v1.0-baseline` failures into two distinct engineering layers — showing that a 22.1% pass rate reflected 5 fixable integration and behavior bugs rather than weak models:

**Layer A — Provider & Protocol Constraints *(catchable by error logs, localized to exact step by Sentry)***
1. **Unbounded Output Budget (HTTP 429 OTPM 1000 — 13/77 turns, 16.9%):** Groq enforces a 1,000 output-tokens-per-minute cap on qwen3.8-27b. Without `max_tokens`, Qwen aborted on Step 1 (trace afecc4f2d4ae4fdabe8852792e03ea11) before invoking a single tool.
2. **Tool-Choice Impedance Mismatch (HTTP 400 tool_choice — 14/77 turns, 18.2%):** smolagents hardcodes `tool_choice="required"` in ToolCallingAgent (crashing gpt-oss models on plain-text answers), while gpt-oss-20b leaked native tool calls inside CodeAgent ("Tool choice is none", 0/4).

**Layer B — Agent Behavior Bugs *(invisible without span-level Agent Tracing)***
3. **Raw JSON Payload Bloat (HTTP 413 ITPM/TPM — 17/77 turns, 22.1%):** Raw tool outputs returned 7,634 B per PyPI package, 4,730 B per npm package, and 2,642 B for 72-hour Open-Meteo arrays — exceeding Groq's 7K ITPM / 8K TPM ceiling (trace 50e20f7c05bc435fa48f595c2901f032 burned 16,071 tokens before failing on B01; trace 0db950470c724e3e90d804357fdf8af0 failed on Step 2).
4. **Sandbox Friction & Parse Retry Spirals (13/77 step errors + 1/77 max-steps):** Unauthorized `import statistics` / `re`, unclosed code blocks, and verbose `print()` output triggered multi-step retry spirals burning 30,232 tokens on C02 (trace 6c39a3d3deec4b0b9a486bf8b7eb3260) and 20,476 tokens on A03 (trace 8b598cbad1d343bf93e33b76d7795229), while handled sandbox exceptions grouped into Sentry Issue SENTRY-SMOLAGENTS-3.
5. **Hallucinated Tool Names & Schema Drift (HTTP 400 — 6/77 turns, 7.8%):** Trace 8171fda3449b4a4f8717bc41f2533885 captured Qwen attempting to call `get_weather.Forecast` instead of `get_weather_forecast`.

![Failing V1 traces showing a 30.2K token retry spiral and an HTTP 413 payload bloat crash](docs/screenshots/05_trace_v1_failures_side_by_side.png)

![Sentry Issue SENTRY-SMOLAGENTS-3 linking InterpreterError directly to the failing python_interpreter span](docs/screenshots/06_sentry_issue_interpreter_error.png)
*SENTRY-SMOLAGENTS-3 grouped 3 recurring `InterpreterError` events across releases (mechanism: smolagents, handled: true, In App frame at `sentry_smolagents/integration.py:1103` — proving handled sandbox errors are captured without breaking smolagents's Step-2 self-recovery loop).*

### How I Fixed It

Five fixes in `v2.0-optimized` mapped 1-to-1 to the Sentry findings (tagged via `smolagents.optimization_profile`, `smolagents.v2_max_tokens`, and `smolagents.routed_by`):

1. **Tool Output Projection (`tools.py`, `mode="v2"`):** Projected external API responses into compact schemas while keeping `read_oss_audit_csv` raw for fair messy-data testing — reducing live payload bytes across the 5 external APIs by -87.0% (19,935 B → 4,187 B across all 6 tools; PyPI 7,634 B → 206 B / -97.3%; npm -95.5%; Open-Meteo -86.6%).
2. **Provider-Aware Output Budget (`V2ModelAdapter`):** Auto-caps `max_tokens=800` for qwen3.8-27b below Groq's 1,000 OTPM wall without creating duplicate spans.
3. **Tool-Choice Impedance Guard (`V2ModelAdapter`):** Switches ToolCallingAgent to `tool_choice="auto"` with a `<think>`-aware plain-text `final_answer` fallback, and strips tool schemas plus injects strict Python-only rules for CodeAgent.
4. **Sandbox Hardening:** Pre-authorizes `json`, `re`, `math`, `statistics`, `datetime`, `csv`, and `io`, and caps `max_print_outputs_length=2000`.
5. **`AdaptiveAgentRouter`:** Routes code-incompatible small models (gpt-oss-20b) and simple lookups to V2 ToolCallingAgent while routing multi-item/CSV tasks on capable models to V2 CodeAgent.

All 3 API/protocol crash classes (HTTP 413, HTTP 429 OTPM, HTTP 400 tool_choice) dropped from 44/77 (57.1%) to 0/56 (0.0%, -100%), and Max steps dropped from 1/77 to 0/56 (-100%). Remaining V2 errors are 11/56 tool-schema or hallucinated-tool HTTP 400s concentrated in gpt-oss-120b ToolCallingAgent (e.g., `answer`, `json`, or `filter_category: null`), previously masked in V1 by Step-1 `tool_choice` crashes.

Note the two V2 pass rates referenced across the dashboard and report: **75.0% (42/56)** covers all clean V2 turns (matching the Analytics tab in the demo video at 2:30), while **77.3% (34/44)** covers the exact 44 V1↔V2 matched pairs.

A subtle trap shows up if you only compare raw per-turn averages: across the 44 matched pairs, raw average tokens/turn rose +32.8% (5,348 → 7,101) and raw P50 latency rose +25.7% (22.1s → 27.8s). That happens because 29/44 V1 turns died early and cheaply on Step 1 (0–2K tokens, doing zero useful work). Evaluated on PASS-only tokens (-14.8% matched; -22.8% overall), Tokens/PASS (-60.9%), and estimated $/PASS (-55.8%), real efficiency improves substantially (and on gpt-oss-120b CodeAgent alone, P50 latency fell -38.5%, 28.1s → 17.3s):

- **Estimated Cost (44 Matched Pairs, Sentry catalog rates):** $/PASS fell $0.00785 → $0.00347 (-55.8%), or $78.47 → $34.66 per 10,000 passing tasks; estimated wasted spend fell $0.0470 → $0.0163 (-65.3%).
- **Estimated Cost (All Clean Turns, 77 → 56):** $/PASS fell $0.00934 → $0.00349 (-62.6%), or $93.39 → $34.88 per 10,000 passes; estimated wasted spend dropped $0.0807 → $0.0230 (-71.5%).

| Scope (V1 → V2) | Turns | Pass Rate (V1 → V2) | Err Runs | Wasted Tok % | Tokens / PASS | PASS-only Tok | Est. $/10K PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Clean Turns** | 77 → 56 | 22.1% → **75.0% (+52.9pp)** | 50 → **11** | 55.3% → **19.0%** | 24,537 → **10,448 (-57.4%)** | 10,969 → **8,466** | $93.39 → **$34.88** |
| **ALL MATCHED PAIRS** | **44** | **22.7% → 77.3% (+54.6pp)** | **29 → 7** | **62.6% → 18.3%** | **23,529 → 9,189 (-60.9%)** | **8,809 → 7,504** | **$78.47 → $34.66** |
| gpt-oss-120b · CodeAgent | 14 | 50.0% → 85.7% (+35.7pp) | 3 → 0 | 55.0% → 9.8% | 18,895 → 8,292 (-56.1%) | 8,495 → 7,477 | $53.30 → $23.20 |
| gpt-oss-120b · ToolCallingAgent | 6 | 0.0% → 33.3% (+33.3pp) | 6 → 4 | 100.0% → 42.7% | n/a → 27,302 | n/a → 15,652 | n/a → $69.56 |
| qwen3.8-27b · CodeAgent | 10 | 10.0% → 90.0% (+80.0pp) | 9 → 0 | 60.0% → 13.6% | 19,057 → 7,743 (-59.4%) | 7,614 → 6,688 | $103.01 → $44.94 |
| qwen3.8-27b · ToolCallingAgent | 10 | 20.0% → 90.0% (+70.0pp) | 7 → 1 | 52.7% → 0.0% | 22,229 → 6,282 (-71.7%) | 10,504 → 6,282 | $116.59 → $33.79 |
| gpt-oss-20b · ToolCallingAgent | 4 | 0.0% → 50.0% (+50.0pp) | 4 → 2 | 100.0% → 45.8% | n/a → 16,049 | n/a → 8,695 | n/a → $26.14 |

The same V1 early-crash effect explains Sentry's 7D Release Comparison (screenshot 11): total `v2.0-optimized` tokens (455,629 across 175 LLM calls, including demo/TPD runs beyond the 133 clean benchmark turns) slightly exceed `v1.0-baseline` (430,789 across 185 LLM calls), yet `v2.0-optimized` completed more tool calls (255 vs 218) in fewer LLM calls while cutting peak P95 duration roughly in half (~2.8min → ~1.3min / 48s).

![In-Sentry Release Comparison filtering AI Agents Overview by v1.0-baseline vs v2.0-optimized](docs/screenshots/11_sentry_releases_v1_vs_v2.png)

| Task (Model · Agent) | V1 Baseline Trace | V2 Optimized Trace | Outcome & Takeaway |
|---|---|---|---|
| A03 (120b CodeAgent) | 8b598cba · FAIL (Max steps), 7 steps, 20,476 tok, 126.7s | 46e81967 · **PASS**, 1 step, 2,994 tok, 12.7s | -85.4% tokens, -90.0% latency, FAIL → PASS |
| B01 (Qwen ToolCallingAgent) | 0db95047 · ERROR (HTTP 413), 2,813 tok, 15.0s | c17eba5e · **PASS**, 2 steps, 6,296 tok, 24.5s | Payload projection turned HTTP 413 into 2-step PASS |
| B01 (20b Rescue) | 50e20f7c (Tool) · ERROR (HTTP 413), 16,071 tok, 111.0s | ba616823 (Adaptive) · **PASS**, 15,523 tok, 75.4s | Crash → PASS via projection + plain-text fallback |
| C02 (120b CodeAgent) | 6c39a3d3 · FAIL (parse spiral), 6 steps, 30,232 tok, 97.8s | e7359468 · 0 parse errs, 1 step, 3,746 tok, 3.0s · eval: FAIL | -87.6% tok / -97.0% lat — still wrong answer format. Stopping a retry spiral does not guarantee correctness. |

![Side-by-side comparison of Task A03 V1 retry spiral vs V2 single-step pass](docs/screenshots/07_trace_a03_v1_vs_v2.png)

**Demo Token-Burst Monitor (Monitor 11258536):** To verify live Sentry alerting on token-burn surges, I configured Smolagents AI Token & Retry Guard (Monitor 11258536) as a Demo Token-Burst Monitor watching `sum(gen_ai.usage.total_tokens)` over 5-minute windows on `span.op:gen_ai.chat` with Medium (6,000 tokens / 5 min), High (10,000 tokens / 5 min), and Resolve <= 6,000 email alerts. Only the Medium (6,000 tokens / 5 min) level sits below the 8,466-token average of a single passing turn, while High is 10,000 tokens — intentionally setting Medium sensitively so we could verify end-to-end firing and auto-resolution during local benchmark batches (triggering and auto-resolving SENTRY-SMOLAGENTS-N — Sentry's base-36 short issue ID, not a placeholder — on Dec 13 and SENTRY-SMOLAGENTS-Q on Dec 15). In production, place aggregate burst alarms at 2×–3× P95 traffic and pair them with per-run guards like `p95(smolagents.turn_steps)` or tool-error counts. Peak 5-minute volume dropped from >110K (V1) to ~55K (V2), reflecting both lower per-turn waste and smaller batch sizes per window.

![Sentry Spans Metric Monitor Smolagents AI Token & Retry Guard showing Medium Priority 6K and High Priority 10K thresholds](docs/screenshots/09_sentry_alert_monitor.png)

### Putting the "~30% Fewer Steps" Claim on Trial

To test Hugging Face's claim fairly — same model, same task, same compact V2 payloads — I ran **24 controlled same-model V2 pairs** (14 tasks on gpt-oss-120b plus 10 tasks on qwen3.8-27b). All deltas below are oriented as CodeAgent vs ToolCallingAgent (negative = CodeAgent lower). Because wall-clock P50 latency is heavily affected by Groq free-tier rate limits (1,000 OTPM and 429 retry backoffs), the architectural verdict below rests on **Steps and Tokens** rather than raw latency:

| Scope | Model | Paired | Code Pass | Tool Pass | Code/Tool Err | Code vs Tool Steps | Code vs Tool Avg Tok | Code vs Tool P50 (s)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL PAIRED** | openai/gpt-oss-120b | 14 | **12/14 (85.7%)** | 6/14 (42.9%) | **0 / 8** | 2.07 vs 4.71 (**-56.1%**) | 7,107 vs 10,064 (**-29.4%**) | 17.3 vs 43.0 (-59.8%) |
| **ALL PAIRED** | qwen/qwen3.8-27b | 10 | 9/10 (90.0%) | 9/10 (90.0%) | **0 / 1** | 2.10 vs 2.00 (**+5.0%**) | 6,968 vs **5,653** (**+23.3%**) | 40.1 vs 20.0 (+100.1%) |
| **ALL PAIRED** | **Combined** | **24** | **21/24 (87.5%)** | **15/24 (62.5%)** | **0 / 9** | **2.08 vs 3.58 (-41.9%)** | **7,050 vs 8,226 (-14.3%)** | 30.5 vs 26.2 (+16.5%) |

*\*P50 latency includes Groq free-tier rate-limit pacing (1,000 OTPM / 429 backoff); see trace 28caf626 below.*

<details>
<summary>Expand category-level breakdown & exact Paired Sign Test / 95% Bootstrap CI (2,000 resamples, seed=42)</summary>

| Category | Model | Paired | Code Pass | Tool Pass | Code/Tool Err | Code vs Tool Steps | Code vs Tool Avg Tok | Code vs Tool P50 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| simple_lookup | openai/gpt-oss-120b | 6 | 5/6 (83.3%) | 2/6 (33.3%) | 0 / 4 | 1.50 vs 4.67 (-67.9%) | 4,515 vs 9,101 (-50.4%) | 13.1 vs 45.7 |
| multi_item_aggregation | openai/gpt-oss-120b | 6 | 6/6 (100.0%) | 4/6 (66.7%) | 0 / 2 | 3.00 vs 5.83 (-48.5%) | 10,866 vs 13,930 (-22.0%) | 43.6 vs 42.4 |
| messy_data (C01–C02) | openai/gpt-oss-120b | 2 | 1/2 (50.0%) | 0/2 (0.0%) | 0 / 2 | 1.00 vs 1.50 (-33.3%) | 3,612 vs 1,353† | 6.9 vs 11.2 |
| simple_lookup | qwen/qwen3.8-27b | 6 | 5/6 (83.3%) | 5/6 (83.3%) | 0 / 1 | 2.17 vs 2.00 (+8.5%) | 6,687 vs 5,262 (+27.1%) | 35.2 vs 18.5 |
| multi_item_aggregation | qwen/qwen3.8-27b | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 0 / 0 | 2.00 vs 2.00 (0.0%) | 7,391 vs 6,241 (+18.4%) | 48.9 vs 21.0 |

*†On C01/C02, gpt-oss-120b ToolCallingAgent crashed early (0 tok on C01 nullable-arg schema; 2,706 tok on C02 hallucinated tool `json`), depressing its raw token average.*

**Exact two-sided Paired Sign Test & 95% Bootstrap CI (Code − Tool):**
- gpt-oss-120b (n=14): steps -2.64 (95% CI [-3.64, -1.71], 11/0/3, p = 0.001); tokens -2,956 (95% CI [-6,184, +194], 9/5/0, p = 0.424 — CI crosses zero only due to C01/C02 early crashes).
- qwen3.8-27b (n=10): steps +0.10 (95% CI [-0.20, +0.40], 1/2/7, p = 1.0); tokens +1,315 (95% CI [+2, +2,745], 1/9/0, p = 0.0215).

</details>

![Sentry waterfalls comparing sequential 5-step ToolCallingAgent on gpt-oss-120b vs 4-way parallel ToolCallingAgent on qwen3.8-27b](docs/screenshots/12_trace_same_model_v2_reversal.png)

Look closely at the final 17.74s `gen_ai.chat` span inside 28caf626 (left panel): Sentry's child `http.client` spans expose a 145.98ms yellow POST followed by a ~16s Groq 429 retry backoff before the 1.58s succeeding POST. Even excluding that ~16s provider backoff, ToolCallingAgent still needed 5 sequential steps (14,201 tokens) vs CodeAgent's 1 step (ee769218, 3,409 tokens, -76.0%).

**The 3-Branch Verdict:**

1. **Sequential tool-calling model (gpt-oss-120b) — Claim Confirmed:** ToolCallingAgent averaged just 0.64 tool calls per LLM call (42 / 66), so CodeAgent cut steps by **-56.1%** (p = 0.001), cut raw avg tokens by **-29.4%**, and doubled accuracy (85.7% vs 42.9%). While per-pass ratios look even larger (-64.7% Tokens/PASS and -61.4% est. $/10K passes, $23.20 vs $60.12), those ratios are amplified by ToolCallingAgent's schema error rate (42.9% vs 85.7% pass) — making -56.1% steps and -29.4% avg tokens the cleanest architectural comparison.
2. **Parallel tool-calling model (qwen3.8-27b) — Claim Breaks Down on Qwen (Step Parity; ToolCallingAgent Wins on Tokens & Est. Cost):** On lookup and multi-item aggregation tasks (A*/B*, excluding messy CSV C* tasks), Hugging Face's step advantage disappears (2.10 vs 2.00 overall, p = 1.0; 2.00 vs 2.00 on multi-item aggregation). Sentry traces show two combined factors rather than parallelism alone: first, Qwen's ToolCallingAgent averaged 1.60 tool calls per LLM call (32 / 20, 2.5× gpt-oss-120b's fan-out), firing 4–5 concurrent calls in Step 1 (B02 trace b69c0550 finished in 2.83s; the other 3 multi-item tasks finished in 20.0s–24.5s). Second, ToolCallingAgent carried a lighter system prompt and generated 2.6× fewer output tokens per turn (164.7 vs 430.8; 82.3 vs 205.1 per LLM call), staying clear of Groq's 1,000 OTPM ceiling. Together, CodeAgent used +23.3% more tokens than ToolCallingAgent — equivalently, ToolCallingAgent saved 18.9% tokens (p = 0.0215; $33.79 vs $44.94 / 10K passes; 0.0% wasted tokens). Because n=10 is small (95% bootstrap CI lower bound at +2 tokens) and only two models were compared, we attribute the gap jointly to parallel tool fan-out plus shorter prompts/outputs rather than 100% to parallelism alone, while the 4-way concurrent fan-out mechanism in trace b69c0550 is directly observed.
3. **Small-model routing (gpt-oss-20b, separate n=4 diagnostic):** `AdaptiveAgentRouter` avoids the incompatible CodeAgent path (0/4 in V1 due to HTTP 400 "Tool choice is none") by routing to V2 ToolCallingAgent. Across two runs of those 4 tasks (2/4 direct plus 4/4 via router), V2 ToolCallingAgent on gpt-oss-20b achieved **6/8 (75.0%)** — the difference between 2/4 and 4/4 reflects single-trial LLM JSON tool-call variance on a small sample (n=4), not the router outperforming ToolCallingAgent.

**Takeaway:** Inspect your model's Sentry waterfall before choosing an agent architecture. Use CodeAgent for sequential tool callers and messy Python/CSV transforms; consider parallel ToolCallingAgent for lookup and multi-item aggregation tasks when your model reliably dispatches concurrent tool calls with compact output budgets.

### Engineering Limitations & Transparency

- **Internal SDK Hook & Monkey-Patching:** Suppressing duplicate `OpenAIIntegration` spans relies on Sentry SDK's internal `_AgentFrameworkChatGenerationContext` alongside runtime patching of smolagents classes; `pyproject.toml` (v0.2.1) pins `sentry-sdk>=3.1.0,<4.0.0` and `smolagents>=1.26.0,<2.0.0`.
- **Groq Free-Tier Latency Noise:** Wall-clock latencies (including ~10–16s sleeps visible in traces 04, 07, and 28caf626, as well as Qwen's 40.1s vs 20.0s P50 split) are heavily influenced by Groq's free-tier 1,000 OTPM and 429 retry backoffs. Core comparisons therefore prioritize deterministic step and token counts.
- **Scope Gaps (Qwen C* & V2 D*):** Due to Groq's rolling 200K TPD limit, qwen3.8-27b V2 covered lookup and multi-item aggregation tasks (A*/B*) only and did not run messy CSV C* tasks. Multi-turn Conversations (D02, screenshot 08) were captured in `v1.0-baseline` and not re-run in `v2.0-optimized`.
- **Bundled Fixes & Single-Trial Variance:** `v2.0-optimized` evaluates all 5 fixes jointly (no single-fix ablation runs) with 1 trial per task; LLM nondeterminism still introduces run-to-run variance (e.g., 120b CodeAgent B01 took 1 step in V1 vs 3 steps in V2, and 20b ToolCallingAgent scored 2/4 direct vs 4/4 via router for 6/8 combined).
- **PII Hygiene:** `_should_collect_ai_data()` defaults to `False` when neither `data_collection["gen_ai"]` nor `send_default_pii` is set; benchmark scripts explicitly enable `data_collection={"gen_ai": {"inputs": True, "outputs": True}}` for observability, whereas production apps handling sensitive user data should disable prompt capture or attach Sentry `before_send_transaction` scrubbing.

---

## Traces and Screenshots

All 12 screenshots embedded inline across this post come directly from our live Sentry workspace (`sentry-smolagents`) and FastAPI demo UI. Use this index to cross-reference each visual with its exact trace or entity ID:

| # | Screenshot / Sentry View | Trace / Entity ID | What It Proves |
|---:|---|---|---|
| 01 | AI Agents Overview (01_sentry_ai_agents_overview.png) | 24h project window | 317 LLM calls, 746,400 tokens, 432 tool calls, $0.263 Sentry-estimated cost |
| 02 | Model Details (02_sentry_models_details.png) | 3 Groq models | gpt-oss-120b reasoning-token overhead vs Qwen & 20b |
| 03 | Tool Details (03_sentry_tools_details.png) | `python_interpreter` + 5 APIs | Separates sandbox execution latency/errors from external HTTP tool calls |
| 04 | B01 CodeAgent Waterfall (04_trace_b01_codeagent_waterfall.png) | fe91c62065484d65 | 3-level nested span tree: 1 step, 5 PyPI calls inside `python_interpreter`, 3,197 tok |
| 05 | V1 Failure Autopsies (05_trace_v1_failures_side_by_side.png) | 6c39a3d3 / 50e20f7c | C02 30.2K-token parse-retry spiral vs B01 HTTP 413 payload-bloat crash |
| 06 | Sentry Issue Detail (06_sentry_issue_interpreter_error.png) | SENTRY-SMOLAGENTS-3 | Handled `InterpreterError` linked directly to `integration.py:1103` without breaking retries |
| 07 | A03 Before vs After (07_trace_a03_v1_vs_v2.png) | 8b598cba → 46e81967 | 7 steps / 20,476 tok / 126.7s FAIL → 1 step / 2,994 tok (-85.4%) / 12.7s PASS |
| 08 | Sentry Conversations (08_sentry_conversations_d02.png) | v1.0-baseline-D02-code-52036799 | 3-turn npm memory thread (cb93df9f, d17386a8, 50abcff3) unified cleanly, 3/3 PASS |
| 09 | Demo Token-Burst Monitor (09_sentry_alert_monitor.png) | Monitor 11258536 | 5-min aggregate token-burst alarm (Medium 6K / High 10K), auto-resolved N & Q |
| 10 | Live FastAPI Web Demo (10_web_demo_ui.png) | `scripts/run_web_demo.py` | Side-by-side V1 vs V2 Playground + Analytics tab reading real checkpoints (75.0% V2) |
| 11 | In-Sentry Release Compare (11_sentry_releases_v1_vs_v2.png) | v1.0-baseline vs v2.0-optimized | 7D release filter inside Sentry UI: more tool calls (255 vs 218) in fewer LLM calls, half P95 |
| 12 | Same-Model V2 Waterfall (12_trace_same_model_v2_reversal.png) | 28caf626 vs b69c0550 | 120b 5-step sequential staircase (+16s 429 backoff) vs Qwen 4-way parallel fan-out (2.83s) |

---

## Bonus

### 1. Multi-Turn Conversations (`gen_ai.conversation.id`)
Multi-turn sessions bind a shared `gen_ai.conversation.id` via `smolagents_trace_context(...)` with `reset=False`, tracking `smolagents.turn_steps` separately from cumulative `smolagents.memory_steps_total`. In Sentry Explore → Agents → Conversations, our 3-turn npm thread D02 (v1.0-baseline-D02-code-52036799, 3/3 PASS across cb93df9f, d17386a8, 50abcff3) groups cleanly into one timeline.

![Sentry Conversations view grouping 3 turns of D02 under v1.0-baseline-D02-code-52036799](docs/screenshots/08_sentry_conversations_d02.png)

### 2. Broken Tool Calls Separated by Root Cause
- **Model hallucinations:** `get_weather.Forecast` (trace 8171fda3), `answer` (77c04421), `json` (94ddc6c0), `download` (a6e89d7a).
- **Provider / schema rejections:** 14/77 → 0/56 (-100%) `tool_choice` crashes eliminated via Fix #3; nullable `filter_category: null` schema error caught on C01 (63bc4e70).
- **Sandbox execution crashes:** Handled `InterpreterError` linked directly to Sentry Issue SENTRY-SMOLAGENTS-3 without breaking smolagents's retry loop.

### 3. Wasted Tokens & Cost Eliminated
- **Matched-pair waste (44 pairs):** Wasted tokens fell 62.6% → 18.3% (55.3% → 19.0% across all 133 runs), Tokens/PASS dropped -60.9% (23,529 → 9,189), and estimated $/PASS dropped -55.8% ($78.47 → $34.66 per 10K passes).
- **Spirals & payload bloat:** A03 (-85.4% tok), C02 (-87.6% tok), and -87.0% external API payload projection (PyPI -97.3%).

---

## Open-Source Credits & Attribution

All tracing code (`src/sentry_smolagents/`), real-API benchmark tools, deterministic evaluator, V2 optimizations, and FastAPI demo UI were written originally for this challenge using:
- [Sentry Python SDK](https://github.com/getsentry/sentry-python) (MIT) · [Hugging Face smolagents](https://github.com/huggingface/smolagents) (Apache-2.0) · [OpenAI Python SDK](https://github.com/openai/openai-python) (Apache-2.0)
- [FastAPI](https://github.com/fastapi/fastapi) (MIT) · [Uvicorn](https://github.com/encode/uvicorn) (BSD-3-Clause) · [HTTPX](https://github.com/encode/httpx) (BSD-3-Clause) · [pytest](https://github.com/pytest-dev/pytest) (MIT)
- Live APIs & Inference: [Groq Cloud](https://groq.com), [PyPI JSON API](https://docs.pypi.org/api/json/), [npm Registry](https://github.com/npm/registry), [Open-Meteo](https://open-meteo.com/), and [Hacker News Firebase API](https://github.com/HackerNews/API).
- UI Polish Methodology: [`unslop`](https://github.com/heydamir/unslop) by Damir Sokolovsky (`@heydamir`, CC BY 4.0).
