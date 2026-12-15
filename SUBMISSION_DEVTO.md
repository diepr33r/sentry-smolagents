---
title: "Sentry Had No Tracing for Hugging Face smolagents. I Built It — and Put the '30% Fewer Tokens' Claim on Trial"
published: true
tags: devchallenge, sentrychallenge, ai, python
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

> **TL;DR:** I built `sentry-smolagents` (`v0.2.0`), a drop-in Sentry AI Agent Monitoring integration for Hugging Face `smolagents` (`sentry-sdk>=3.1.0,<4.0.0`), and benchmarked **133 clean live-API runs** (`77` V1 + `56` V2) across 3 open-weight Groq models.
> Trace-driven V2 fixes lifted **44 matched-pair pass rates from 22.7% → 77.3% (+54.6pp)**, cut **Wasted Tokens from 62.6% → 18.3%**, slashed **Tokens/PASS by -60.9%**, and eliminated **100%** of `HTTP 413`, `HTTP 429 OTPM`, `HTTP 400 tool_choice`, and `Max steps` failures.
> **The headline surprise (24 controlled same-model V2 pairs):** `CodeAgent` beats `ToolCallingAgent` by **-29.4% tokens & -56.1% steps** on sequential `gpt-oss-120b`, **but `ToolCallingAgent` flips the result (-18.9% tokens, 2× faster)** on parallel tool-calling `qwen/qwen3.8-27b`.

> **Judge Quick-Verify Box:**
> - **Hero Traces:** Sequential vs Code (`B05` `120b`: `ee769218` 1 step / 3.4K tok vs `28caf626` 5 steps / 14.2K tok) · Parallel Reversal (`B02` `qwen`: `b69c0550` 4 concurrent tools in 2.83s) · V1→V2 Rescue (`A03`: `8b598cba` → `46e81967`, -85.4% tok)
> - **Jump to Live Demo Run (2:36):** [YouTube Walkthrough @ 2m36s](https://www.youtube.com/watch?v=kYRzI7dv-xM&t=156s)
> - **Zero-Env Local Verification:** `git clone https://github.com/diepr33r/sentry-smolagents` → `pip install -e .` → `pytest -v` (**22/22 pass offline without `.env`**)

---

## What I Built

Hugging Face's [`smolagents`](https://github.com/huggingface/smolagents) argues that letting an agent write and execute Python in a local sandbox (`CodeAgent`) uses roughly **30% fewer steps and LLM tokens** than step-by-step JSON tool calling (`ToolCallingAgent`).

When I went to put that claim on trial in Sentry, I hit an immediate gap: **`sentry-sdk 3.1.0` ships native AI Agent Monitoring for OpenAI, Anthropic, LangGraph, Pydantic AI, and CrewAI — but had no integration for `smolagents`.** Pointing `OpenAIServerModel` at Sentry gives only flat, context-free `gen_ai.chat` spans: no `gen_ai.invoke_agent` root, no `python_interpreter` span, no nested sandbox tool spans, and duplicate `gen_ai.chat` spans whenever `OpenAIIntegration` auto-activates.

So I built **`sentry-smolagents` (`v0.2.0`)**:
1. **`SmolagentsIntegration`:** Drop-in Sentry AI Agent Tracing for `CodeAgent` and `ToolCallingAgent` (`sentry-sdk>=3.1.0,<4.0.0`, `smolagents>=1.26.0,<2.0.0`).
2. **Zero-Mock Real-API Benchmark Suite:** A **40-turn suite** (28 single-turn tasks + 4 three-turn conversations) spanning **5 zero-key live data sources** — PyPI JSON API, npm Registry + Downloads API, Open-Meteo Forecast API, Hacker News Firebase API, and a real messy CSV (`data/oss_packages_audit.csv` with `"N/A"`, blanks, commas, and `"12.5k"` suffixes) — scored by a deterministic evaluator (zero LLM-as-a-judge). I ran a **24-turn core subset** across 3 open-weight Groq models (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) for **133 clean live-API runs total** (`77` V1 + `56` V2).
3. **Interactive FastAPI Web Demo UI (`scripts/run_web_demo.py`):** Side-by-side **V1 vs V2 Live Playground** with direct **Open in Sentry ↗** links per Trace ID and a **Benchmark Analytics** tab reading live JSONL checkpoints directly from `results/`.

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

- **GitHub Repository (MIT):** https://github.com/diepr33r/sentry-smolagents
- **3m20s Demo Video:** https://www.youtube.com/watch?v=kYRzI7dv-xM

---

## How I Traced My Agent with Sentry

`SmolagentsIntegration` emits a true **3-level Sentry GenAI span hierarchy** without breaking `smolagents`'s retry loop or double-counting tokens:

- **Hierarchy:** `gen_ai.invoke_agent` → `gen_ai.chat` + `gen_ai.execute_tool python_interpreter` → nested `gen_ai.execute_tool <tool_name>` (propagated cleanly even across Windows `LocalPythonExecutor` timeout worker threads via segment-indexed context registries).
- **Zero Duplicate `gen_ai.chat` Spans:** Model calls run inside Sentry SDK 3.1.0's `_AgentFrameworkChatGenerationContext`, suppressing overlapping `OpenAIIntegration` chat spans while preserving standalone OpenAI client tracing outside `smolagents` (`sentry.origin = auto.ai.smolagents`, verified across all 133 runs).
- **No Token Double-Counting:** Standard `gen_ai.usage.*` lives strictly on child `gen_ai.chat` spans; per-turn rollups (`turn_steps`, `tool_error_count`, `interpreter_error_count`, `routed_by`, `v2_max_tokens`) live under `smolagents.*`.
- **Why Build Native Sentry Tracing Instead of Using OpenInference OpenTelemetry?** OpenInference emits generic OTel spans that require an external collector/exporter mapping layer and still collide with `sentry-sdk`'s native `OpenAIIntegration`. `sentry-smolagents` emits Sentry's exact `gen_ai.*` contract in one line (`SmolagentsIntegration()`), unlocking **AI Agents Dashboards**, **Conversations** (`gen_ai.conversation.id`), **handled Issue grouping** (`SENTRY-SMOLAGENTS-3`), and **Spans Metric Monitors** immediately.

---

## Traces and Screenshots: How the Agent Performs

In **`v1.0-baseline`** (`77` clean turns flushed to Sentry), opening Sentry's **AI Agents Overview, Model Details, and Tool Details** dashboards revealed a stark baseline: **64.9% of turns (`50/77`) crashed outright**, only **22.1% (`17/77`) passed**, and **55.3% of all tokens (`230,667 / 417,131`) were wasted on failed runs** — burning **`24,537` tokens per successful task** (`52.93s` PASS-only P50 latency).

| Model | Agent | Clean Turns | Pass Rate | Error Runs | P50 / P95 (s) | Avg Tokens / Turn | Avg Steps |
|---|---|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | `CodeAgent` | 24 | 8/24 (33.3%) | 9 | 21.62 / 97.54 | 8,513.0 | 2.58 |
| `openai/gpt-oss-120b` | `ToolCallingAgent` | 6 | 0/6 (0.0%) | 6 | 26.37 / 47.22 | 2,149.2 | 2.00 |
| `qwen/qwen3.8-27b` | `CodeAgent` | 24 | 7/24 (29.2%) | 17 | 6.35 / 84.88 | 4,230.0 | 1.79 |
| `qwen/qwen3.8-27b` | `ToolCallingAgent` | 15 | 2/15 (13.3%) | 10 | 49.24 / 165.34 | 4,785.9 | 2.07 |
| `openai/gpt-oss-20b` | `CodeAgent` | 4 | 0/4 (0.0%) | 4 | 4.10 / 8.40 | 0.0 | 1.00 |
| `openai/gpt-oss-20b` | `ToolCallingAgent` | 4 | 0/4 (0.0%) | 4 | 42.51 / 101.96 | 6,654.0 | 2.75 |

![Sentry AI Agents Overview showing total runs, latency, token usage, and estimated cost](docs/screenshots/01_sentry_ai_agents_overview.png)

Across the initial 24h benchmark window (`01`–`03`), Sentry recorded **`317` LLM calls**, **`746,400` total tokens** (including **`150,272` cached input tokens** and **`23.1K` reasoning output tokens**), **`432` tool calls**, and **`$0.263` Sentry-estimated cost** *(modeled from Sentry's token pricing catalog on Groq's free tier, not a billed invoice)*. **Model Details** immediately surfaced `gpt-oss-120b`'s heavy reasoning-token overhead (`910.8` output tok/turn) while **Tool Details** highlighted `python_interpreter` latency vs external API calls.

![Sentry AI Agents Model Details comparing gpt-oss-120b, qwen3.8-27b, and gpt-oss-20b](docs/screenshots/02_sentry_models_details.png)

![Sentry AI Agents Tool Details showing python_interpreter and API tool latency and error rates](docs/screenshots/03_sentry_tools_details.png)

When `CodeAgent` avoided infrastructure walls, its 3-level waterfall was unmistakable: on **`B01`** (5 PyPI packages), `gpt-oss-120b CodeAgent` (`fe91c62065484d65aa1d33607e5bee38`) completed in **1 step, `3,197` tokens, `15.42s` (PASS)** by looping over all 5 PyPI calls inside one `python_interpreter` span.

![Nested 3-level CodeAgent trace waterfall on B01 showing python_interpreter and 5 PyPI child spans](docs/screenshots/04_trace_b01_codeagent_waterfall.png)

---

## What Went Wrong

Sentry tracing separated our `v1.0-baseline` failures into **two distinct layers** — proving that a 22.1% baseline wasn't "bad models," but 5 fixable engineering bottlenecks:

### Layer A — Provider & Protocol Constraints *(catchable by error logs, pinpointed to exact step by Sentry)*
1. **Unbounded Output Budget (`HTTP 429 OTPM 1000` — `13/77` turns, `16.9%`):** Groq caps `qwen/qwen3.8-27b` at `1,000` output tokens/minute. Without `max_tokens`, Qwen aborted on Step 1 (`afecc4f2d4ae4fdabe8852792e03ea11`) before invoking a single tool.
2. **Tool-Choice Impedance Mismatch (`HTTP 400 tool_choice` — `14/77` turns, `18.2%`):** `smolagents` hardcodes `tool_choice="required"` in `ToolCallingAgent` (crashing `gpt-oss-*` on plain-text answers), while `gpt-oss-20b` leaked native tool calls inside `CodeAgent` (`Tool choice is none`, failing `4/4`).

### Layer B — Agent Behavior Bugs *(invisible without span-level Agent Tracing)*
3. **Raw JSON Payload Bloat (`HTTP 413 ITPM/TPM` — `17/77` turns, `22.1%`):** Unprojected tool outputs returned `7,634 B` per PyPI package, `4,730 B` per npm package, and `2,642 B` for 72-hour Open-Meteo arrays — blowing past Groq's `7K ITPM / 8K TPM` cap (`50e20f7c05bc435fa48f595c2901f032` burned `16,071` tok before dying on `B01`; `0db950470c724e3e90d804357fdf8af0` died on Step 2).
4. **Sandbox Friction & Parse Retry Spirals (`13/77` step errors + `1/77` max-steps):** Unauthorized `import statistics`/`re`, unclosed `<code>` blocks, and verbose `print()` output drove multi-step spirals burning **`30,232` tokens** on `C02` (`6c39a3d3deec4b0b9a486bf8b7eb3260`) and **`20,476` tokens** on `A03` (`8b598cbad1d343bf93e33b76d7795229`), while handled sandbox exceptions grouped into Sentry Issue **`SENTRY-SMOLAGENTS-3`**.
5. **Hallucinated Tool Names & Schema Drift (`HTTP 400` — `6/77` turns, `7.8%`):** Trace `8171fda3449b4a4f8717bc41f2533885` caught Qwen inventing `'get_weather.Forecast'` instead of `'get_weather_forecast'`.

![Failing V1 traces showing a 30.2K token retry spiral and an HTTP 413 payload bloat crash](docs/screenshots/05_trace_v1_failures_side_by_side.png)

![Sentry Issue SENTRY-SMOLAGENTS-3 linking InterpreterError directly to the failing python_interpreter span](docs/screenshots/06_sentry_issue_interpreter_error.png)
*`SENTRY-SMOLAGENTS-3` grouped 3 recurring `InterpreterError` events across releases (`mechanism: smolagents`, `handled: true`, `In App` frame at `sentry_smolagents/integration.py:1103` — proving handled sandbox errors are captured without breaking `smolagents`'s Step-2 self-recovery loop).*

---

## How I Fixed It (`v2.0-optimized`)

Five targeted fixes in `v2.0-optimized` mapped 1-to-1 to the Sentry findings (tagged with `smolagents.optimization_profile`, `smolagents.v2_max_tokens`, `smolagents.routed_by`):

1. **Tool Output Projection (`tools.py`, `mode="v2"`):** Projected external API responses into compact schemas while keeping `read_oss_audit_csv` raw for fair messy-data testing — cutting live payload bytes across the **5 external APIs by -87.0%** (`19,935 B → 4,187 B` across all 6 tools; PyPI **`7,634 B → 206 B`, -97.3%**; npm **`-95.5%`**; Open-Meteo **`-86.6%`**).
2. **Provider-Aware Output Budget (`V2ModelAdapter`):** Auto-caps `max_tokens=800` for `qwen/qwen3.8-27b` below Groq's `1,000 OTPM` wall without creating duplicate spans.
3. **Tool-Choice Impedance Guard (`V2ModelAdapter`):** Switches `ToolCallingAgent` to `tool_choice="auto"` with a `<think>`-aware plain-text `final_answer` fallback, and strips tool schemas + injects strict Python-only rules for `CodeAgent`.
4. **Sandbox Hardening:** Pre-authorizes `["json", "re", "math", "statistics", "datetime", "csv", "io"]` and caps `max_print_outputs_length=2000`.
5. **`AdaptiveAgentRouter`:** Routes code-incompatible small models (`gpt-oss-20b`) and simple lookups cleanly while keeping `CodeAgent` on heavy Python/CSV workloads.

### Verified V1 → V2 Impact (`44` Exact Matched Pairs & Full Release Efficiency)

Across **all 3 API/protocol crash classes (`HTTP 413`, `HTTP 429 OTPM`, `HTTP 400 tool_choice`)**, failure rate dropped from **`44/77 (57.1%) → 0/56 (0.0%)` (-100%)**, and **`Max steps`** dropped **`1/77 → 0/56` (-100%)**. *(Remaining V2 errors are `11/56` tool-schema / hallucinated-tool `HTTP 400`s concentrated in `gpt-oss-120b ToolCallingAgent` — e.g., calling `'answer'`, `'json'`, or `filter_category: null` — issues previously masked in V1 by Step-1 `tool_choice` crashes.)*

| Scope (V1 → V2) | Turns | Pass Rate (V1 → V2) | Error Runs | **Wasted Tokens %** | **Tokens / PASS** | **PASS-only Avg Tok** | **PASS-only P50 (s)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Clean Turns** (`77` → `56`) | 77 → 56 | 22.1% → **75.0% (+52.9pp)** | 50 → **11** | 55.3% → **19.0%** | 24,537 → **10,448 (-57.4%)** | 10,969 → **8,466 (-22.8%)** | 52.93 → **29.44 (-44.4%)** |
| **ALL MATCHED PAIRS** | **44** | **22.7% → 77.3% (+54.6pp)** | **29 → 7** | **62.6% → 18.3%** | **23,529 → 9,189 (-60.9%)** | **8,809 → 7,504 (-14.8%)** | 26.13 → 27.84 |
| `gpt-oss-120b` · `CodeAgent` | 14 | 50.0% → **85.7% (+35.7pp)** | 3 → **0** | 55.0% → **9.8%** | 18,895 → **8,292 (-56.1%)** | 8,495 → **7,477 (-12.0%)** | 22.28 → **20.29** |
| `gpt-oss-120b` · `ToolCallingAgent` | 6 | 0.0% → **33.3% (+33.3pp)** | 6 → 4 | 100.0% → **42.7%** | n/a → 27,302 | n/a → 15,652 | n/a → 68.22 |
| `qwen/qwen3.8-27b` · `CodeAgent` | 10 | 10.0% → **90.0% (+80.0pp)** | 9 → **0** | 60.0% → **13.6%** | 19,057 → **7,743 (-59.4%)** | 7,614 → **6,688 (-12.2%)** | 10.67* → 39.95 |
| `qwen/qwen3.8-27b` · `ToolCallingAgent` | 10 | 20.0% → **90.0% (+70.0pp)** | 7 → **1** | 52.7% → **0.0%** | 22,229 → **6,282 (-71.7%)** | 10,504 → **6,282 (-40.2%)** | 58.98 → **20.11 (-65.9%)** |
| `gpt-oss-20b` · `ToolCallingAgent` | 4 | 0.0% → **50.0% (+50.0pp)** | 4 → **2** | 100.0% → **45.8%** | n/a → 16,049 | n/a → 8,695 | n/a → 41.01 |

*\*Single passing V1 Qwen CodeAgent turn (`n=1`) was a 1-step lookup; 9/10 V1 Qwen turns crashed immediately on Step 1.*

Filtering Sentry's **AI Agents Overview** directly by `Release` confirms the shift inside Sentry UI itself: `v2.0-optimized` executed **more total tool calls (`255` vs `218`) in fewer LLM calls (`175` vs `185`)** while cutting peak P95 duration roughly in half (`~2.8min → ~1.3min / 48s`).

![In-Sentry Release Comparison filtering AI Agents Overview by v1.0-baseline vs v2.0-optimized](docs/screenshots/11_sentry_releases_v1_vs_v2.png)

### Honest Before / After Hero Trace Pairs

| Task (Model · Agent) | V1 Baseline Trace | V2 Optimized Trace | Outcome & Honest Takeaway |
|---|---|---|---|
| **`A03`** (`120b CodeAgent`) | `8b598cba` · FAIL (Max steps), 7 steps, `20,476` tok, `126.7s` | `46e81967` · **PASS**, 1 step, `2,994` tok, `12.7s` | **-85.4% tokens, -90.0% latency, FAIL → PASS** |
| **`B01`** (`qwen ToolCalling`) | `0db95047` · ERROR (`HTTP 413`), `2,813` tok, `15.0s` | `c17eba5e` · **PASS**, 2 steps, `6,296` tok, `24.5s` | **Payload projection turned HTTP 413 into 2-step PASS** |
| **`B01`** (`20b` Rescue) | `50e20f7c` (`Tool`) · ERROR (`HTTP 413`), `16,071` tok, `111.0s` | `ba616823` (`Adaptive`) · **PASS**, `15,523` tok, `75.4s` | **Crash → PASS via payload projection + plain-text fallback** |
| **`C02`** (`120b CodeAgent`) | `6c39a3d3` · FAIL (parse spiral), 6 steps, `30,232` tok, `97.8s` | `e7359468` · 0 parse errs, 1 step, `3,746` tok, `3.0s` · **`eval: FAIL`** | **-87.6% tok / -97.0% lat — but wrong answer format.** Stopping a retry spiral does not automatically guarantee correctness! |

![Side-by-side comparison of Task A03 V1 retry spiral vs V2 single-step pass](docs/screenshots/07_trace_a03_v1_vs_v2.png)

### Production Guardrail: Sentry Spans Metric Monitor

To catch token-burn regressions automatically, I configured **`Smolagents AI Token & Retry Guard`** watching `sum(gen_ai.usage.total_tokens)` on `span.op:gen_ai.chat` with **Medium Priority `> 6,000`**, **High Priority `> 10,000`**, and **`Resolve <= 6,000`** Email Alerts. The monitor proved itself live by triggering incident **`SENTRY-SMOLAGENTS-N`** *(Sentry's base-36 short issue ID, not a placeholder)* and auto-resolving (`29min`) once 5-minute aggregate volume dropped back `<= 6,000`. Peak 5-minute burst volume fell from `>110K` (V1) to `~55K` (V2) — reflecting both lower per-turn waste and smaller batch sizes per window.

![Sentry Spans Metric Monitor Smolagents AI Token & Retry Guard showing Medium Priority 6K and High Priority 10K thresholds](docs/screenshots/09_sentry_alert_monitor.png)

---

## Putting Hugging Face's "~30% Fewer Steps & Tokens" Claim on Trial

To test Hugging Face's claim fairly — **same model, same task, same compact V2 payloads** — I ran **24 controlled same-model V2 pairs** (`14` tasks on `openai/gpt-oss-120b` + `10` tasks on `qwen/qwen3.8-27b`). The result surprised me completely:

| Scope / Category | Model | Paired | Code Pass | Tool Pass | Code/Tool Err | Code vs Tool Steps | Code vs Tool Avg Tok | Code vs Tool P50 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL PAIRED** | `openai/gpt-oss-120b` | 14 | **12/14 (85.7%)** | 6/14 (42.9%) | **0 / 8** | 2.07 vs 4.71 (**-56.1%**) | 7,107 vs 10,064 (**-29.4%**) | **17.3** vs 43.0 (**-59.8%**) |
| **ALL PAIRED** | `qwen/qwen3.8-27b` | 10 | 9/10 (90.0%) | 9/10 (90.0%) | **0 / 1** | 2.10 vs 2.00 (**+5.0%**) | 6,968 vs **5,653** (**+23.3%**) | 40.1 vs **20.0** (**2× slower**) |
| **ALL PAIRED** | **Combined** | **24** | **21/24 (87.5%)** | **15/24 (62.5%)** | **0 / 9** | **2.08 vs 3.58 (-41.9%)** | **7,050 vs 8,226 (-14.3%)** | 30.5 vs 26.2 |
| `simple_lookup` | `gpt-oss-120b` | 6 | 5/6 (83.3%) | 2/6 (33.3%) | 0 / 4 | 1.50 vs 4.67 (-67.9%) | 4,515 vs 9,101 (-50.4%) | 13.1 vs 45.7 |
| `multi_item_aggregation` | `gpt-oss-120b` | 6 | 6/6 (100.0%) | 4/6 (66.7%) | 0 / 2 | 3.00 vs 5.83 (-48.5%) | 10,866 vs 13,930 (-22.0%) | 43.6 vs 42.4 |
| `messy_data` (`C01–C02`) | `gpt-oss-120b` | 2 | 1/2 (50.0%) | 0/2 (0.0%) | 0 / 2 | 1.00 vs 1.50 (-33.3%) | 3,612 vs 1,353* | 6.9 vs 11.2 |
| `simple_lookup` | `qwen/qwen3.8-27b` | 6 | 5/6 (83.3%) | 5/6 (83.3%) | 0 / 1 | 2.17 vs 2.00 (+8.5%) | 6,687 vs 5,262 (+27.1%) | 35.2 vs 18.5 |
| `multi_item_aggregation` | `qwen/qwen3.8-27b` | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 0 / 0 | 2.00 vs 2.00 (0.0%) | 7,391 vs 6,241 (+18.4%) | 48.9 vs 21.0 |

*\*On `C01`/`C02`, `120b ToolCallingAgent` crashed early (`0` tok on `C01` nullable arg schema; `2,706` tok on `C02` hallucinated tool `'json'`), depressing its raw token average.*

![Sentry waterfalls comparing sequential 5-step ToolCallingAgent on gpt-oss-120b vs 4-way parallel ToolCallingAgent on qwen3.8-27b](docs/screenshots/12_trace_same_model_v2_reversal.png)

### The 3-Branch Verdict
1. **On sequential tool-calling models (`openai/gpt-oss-120b`) — Claim CONFIRMED:** `CodeAgent` cut tokens by **-29.4%** (and **Tokens/PASS by -64.7%**: `8,292` vs `23,482`), cut steps by **-56.1%**, ran **2.5× faster**, and doubled accuracy (**85.7% vs 42.9%**). On `B05` (4 cities weather), `CodeAgent` (`ee769218`) finished in **1 step / `3,409` tok / `5.86s`** vs `ToolCallingAgent` (`28caf626`)'s 5-step staircase (**`14,201` tok / `27.27s`** — **-76.0% tokens**).
2. **On native parallel tool-calling models (`qwen/qwen3.8-27b`) — Claim REVERSES:** Sentry's waterfall (`b69c0550`) exposed why immediately: Qwen dispatches all 4–5 API calls **concurrently in Step 1** (`2.83s` total for 4 PyPI lookups!). That neutralizes `CodeAgent`'s step advantage (`2.0` vs `2.0`), so `ToolCallingAgent`'s lighter system prompt beats `CodeAgent` by **-18.9% tokens (`5,653` vs `6,968`), 2× faster P50 (`20.0s` vs `40.1s`), and `0.0%` wasted tokens**.
3. **Small-model routing (`openai/gpt-oss-20b`, separate `n=4` diagnostic):** `CodeAgent` failed `0/4` (`Tool choice is none`), while `AdaptiveAgentRouter` routing to V2 `ToolCallingAgent` rescued execution to **4/4 (100.0%)**.

**Bottom line:** Don't pick `CodeAgent` blindly — inspect your model's Sentry waterfall first. Use `CodeAgent` for sequential tool callers and messy data/Python aggregation; use parallel `ToolCallingAgent` when your model reliably emits concurrent tool calls!

---

## Bonus

### 1. Multi-Turn Conversations (`gen_ai.conversation.id`)
Every multi-turn run binds a shared `gen_ai.conversation.id` via `smolagents_trace_context(...)` with `reset=False`, tracking `smolagents.turn_steps` separately from cumulative `smolagents.memory_steps_total`. In Sentry **Explore → Agents → Conversations**, our 3-turn npm thread **`D02`** (`v1.0-baseline-D02-code-52036799`, **3/3 PASS** across `cb93df9f`, `d17386a8`, `50abcff3`) renders as one unified conversation timeline.

![Sentry Conversations view grouping 3 turns of D02 under v1.0-baseline-D02-code-52036799](docs/screenshots/08_sentry_conversations_d02.png)

### 2. Broken Tool Calls Caught & Separated by Root Cause
- **Model hallucinations:** `'get_weather.Forecast'` (`8171fda3`), `'answer'` (`77c04421`), `'json'` (`94ddc6c0`), `'download'` (`a6e89d7a`).
- **Provider / schema rejections:** `14/77 → 0/56` (`-100%`) `tool_choice` crashes eliminated via Fix #3; nullable `filter_category: null` schema error caught on `C01` (`63bc4e70`).
- **Sandbox execution crashes:** Handled `InterpreterError` linked directly to Sentry Issue **`SENTRY-SMOLAGENTS-3`** without breaking `smolagents`'s retry loop.

### 3. Wasted Tokens Eliminated
- **Matched-pair wasted token share (`44` pairs):** **`62.6% → 18.3%`** (`55.3% → 19.0%` across all 133 runs), cutting **Tokens / PASS by -60.9%** (`23,529 → 9,189`).
- **Retry spirals & payload bloat:** `A03` (`-85.4%` tok), `C02` (`-87.6%` tok), and `-87.0%` external API payload projection (PyPI `-97.3%`).

---

## Engineering Limitations & Transparency

- **Internal SDK Hook & Monkey-Patching:** Suppressing duplicate `OpenAIIntegration` spans uses Sentry SDK's internal `_AgentFrameworkChatGenerationContext` alongside runtime patching of `smolagents` classes; `pyproject.toml` (`v0.2.0`) therefore pins `sentry-sdk>=3.1.0,<4.0.0` and `smolagents>=1.26.0,<2.0.0`.
- **Bundled Fixes & Single-Trial Variance:** `v2.0-optimized` evaluates all 5 fixes jointly (no single-fix ablation runs) with 1 trial per task (LLM nondeterminism still causes step variance — e.g., `120b CodeAgent B01` ran 1 step in V1 vs 3 steps in V2).
- **PII Hygiene:** `data_collection={"gen_ai": {"inputs": True, "outputs": True}}` is enabled here for benchmark observability; production deployments handling sensitive user data should disable prompt capture or attach Sentry `before_send_transaction` scrubbing.

---

## Demo

![Live FastAPI Web Demo UI showing Playground and Benchmark Analytics tabs](docs/screenshots/10_web_demo_ui.png)

{% embed https://www.youtube.com/watch?v=kYRzI7dv-xM %}

{% embed https://github.com/diepr33r/sentry-smolagents %}

- **GitHub Repository (MIT):** https://github.com/diepr33r/sentry-smolagents
- **Demo Video (3m20s, live run @ 2:36):** https://www.youtube.com/watch?v=kYRzI7dv-xM
- **Run Locally (Zero `.env` Needed for Tests & Analytics):** `pip install -e .` → `pytest -v` (`22/22` pass) → `.venv\Scripts\python.exe scripts\run_web_demo.py` → `http://127.0.0.1:8000`.

## Open-Source Credits & Attribution

All tracing code (`src/sentry_smolagents/`), real-API benchmark tools, deterministic evaluator, V2 optimizations, and FastAPI demo UI were built originally for this challenge using:
- [Sentry Python SDK](https://github.com/getsentry/sentry-python) (MIT) · [Hugging Face `smolagents`](https://github.com/huggingface/smolagents) (Apache-2.0) · [OpenAI Python SDK](https://github.com/openai/openai-python) (Apache-2.0)
- [FastAPI](https://github.com/fastapi/fastapi) (MIT) · [Uvicorn](https://github.com/encode/uvicorn) (BSD-3-Clause) · [HTTPX](https://github.com/encode/httpx) (BSD-3-Clause) · [pytest](https://github.com/pytest-dev/pytest) (MIT)
- Live APIs & Inference: [Groq Cloud](https://groq.com), [PyPI JSON API](https://warehouse.pypa.io/api-reference/json.html), [npm Registry](https://github.com/npm/registry), [Open-Meteo](https://open-meteo.com/), and [Hacker News Firebase API](https://github.com/HackerNews/API).
- UI Polish Methodology: [`unslop`](https://github.com/heydamir/unslop) by Damir Sokolovsky (`@heydamir`, CC BY 4.0).
