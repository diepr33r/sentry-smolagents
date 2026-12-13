---
title: "Sentry Had No Tracing for Hugging Face smolagents. I Built It — and Put the '30% Fewer Tokens' Claim on Trial"
published: false
tags: devchallenge, sentrychallenge, ai, python
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

> **TL;DR:** I built `sentry-smolagents` (`SmolagentsIntegration` for `sentry-sdk 3.1.0` + `smolagents 1.26.0`) emitting 3-level nested `gen_ai.*` spans with zero duplicate `gen_ai.chat` calls, and benchmarked **109 clean live-API turns** (`77` V1 + `32` V2) across 3 open-weight Groq models.
> Using Sentry traces, I fixed 5 root causes in `v2.0-optimized` — cutting external API payload bytes by **-87.0%** (PyPI **-97.3%**), driving **4 of 5 failure classes to 0**, and lifting Matched-Pair Pass Rate from **28.6% → 82.1% (+53.5pp)** (`gpt-oss-120b` **-24.8% tokens / -38.5% P50 latency**; `gpt-oss-20b` Adaptive **0% → 100%**).
> Protected in production with a live Sentry Spans Metric Monitor (`Smolagents AI Token & Retry Guard`) and an interactive FastAPI V1-vs-V2 demo UI.

## What I Built

Hugging Face's [`smolagents`](https://github.com/huggingface/smolagents) takes a bold architectural stance: instead of emitting JSON tool calls one step at a time (`ToolCallingAgent`), its flagship `CodeAgent` writes and executes Python code in a local sandbox — claiming roughly **30% fewer steps and tokens** on multi-step workflows.

There was just one problem when I went to benchmark it in Sentry: **`sentry-sdk` (3.1.0) ships native AI Agent Monitoring for OpenAI, Anthropic, LangGraph, Pydantic AI, and CrewAI, but had no integration for `smolagents`.** Worse, if you naively enable Sentry with `smolagents`'s `OpenAIServerModel`, you only get flat, context-free `gen_ai.chat` calls — no `gen_ai.invoke_agent` root span, no `python_interpreter` execution span, no nested tool spans inside sandboxed Python, and a real risk of duplicate `gen_ai.chat` spans.

So I built **`sentry-smolagents`** — a complete open-source Sentry integration, real-API benchmark harness, trace-driven `v2.0-optimized` engine, and live FastAPI demo UI:

1. **`SmolagentsIntegration` (`sentry-sdk 3.1.0` + `smolagents 1.26.0`):**
   - Emits a true **3-level OpenTelemetry/Sentry GenAI span tree**:
     `gen_ai.invoke_agent` → `gen_ai.chat` + `gen_ai.execute_tool python_interpreter` → nested `gen_ai.execute_tool <tool_name>` (even across Windows `LocalPythonExecutor` timeout worker threads via segment-indexed registries).
   - **Eliminates double-tracing** using Sentry SDK 3.1.0's `_AgentFrameworkChatGenerationContext`, so `OpenAIServerModel` produces **exactly 1 `gen_ai.chat` span** (`sentry.origin = auto.ai.smolagents`) with full token usage and provider metadata.
   - Prevents token double-counting by storing per-turn rollups under `smolagents.*` while leaving `gen_ai.usage.*` strictly on child `gen_ai.chat` spans.
   - Binds multi-turn sessions via `smolagents_trace_context(conversation_id=...)` so Sentry's **Conversations** view groups related turns together.
2. **Zero-Mock Real-API Benchmark Suite (40 Turns):**
   - **5 live, zero-key data sources:** PyPI JSON API, npm Registry + Downloads API, Open-Meteo Forecast API, Hacker News Firebase API, and a real messy local CSV (`data/oss_packages_audit.csv` with `"N/A"`, blanks, commas, and `"12.5k"` suffixes).
   - **3 open-weight models on Groq:** `openai/gpt-oss-120b` (Large), `qwen/qwen3.8-27b` (Medium), and `openai/gpt-oss-20b` (Small).
   - **Deterministic ground-truth evaluator** (zero LLM-as-a-judge).
3. **Live FastAPI Web Demo UI (`scripts/run_web_demo.py`):**
   - Side-by-side **V1 vs V2 Live Playground** with direct **Open in Sentry ↗** links per Trace ID and a **Benchmark Analytics** tab reading live CSV/JSONL checkpoints directly from `results/`.

### 10-Line Integration Quickstart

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

- **GitHub Repository:** `https://github.com/diepr33r/sentry-smolagents`
- **3m20s Demo Video:** `https://www.youtube.com/watch?v=kYRzI7dv-xM`

---

## How the Agent Performs (Latency, Tokens, Cost)

I ran **`v1.0-baseline`** across all three open-weight models (`77` clean, deduplicated turns flushed to Sentry; `0` duplicate `gen_ai.chat` spans). Opening Sentry's **AI Agents Dashboards** (**Overview**, **Model Details**, and **Tool Details**) immediately exposed an uncomfortable truth: before optimization, raw API payloads and provider quirks caused **64.9% of runs (`50 / 77`) to crash outright**, leaving overall accuracy dismal despite burning hundreds of thousands of tokens.

| Model | Agent | Clean Turns | Pass Rate | Error Runs | P50 / P95 Latency | Total In / Out / Tot Tokens | Avg Tokens / Turn | Avg Steps | Tool / Interp Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | `CodeAgent` | 24 | 8/24 (33.3%) | 9 | 21.62s / 97.54s | 182,455 / 21,858 / 204,313 | 8,513.0 | 2.58 | 1 / 5 |
| `openai/gpt-oss-120b` | `ToolCallingAgent` | 6 | 0/6 (0.0%) | 6 | 26.37s / 47.22s | 12,370 / 525 / 12,895 | 2,149.2 | 2.00 | 0 / 0 |
| `qwen/qwen3.8-27b` | `CodeAgent` | 24 | 7/24 (29.2%) | 17 | 6.35s / 84.88s | 97,475 / 4,044 / 101,519 | 4,230.0 | 1.79 | 1 / 1 |
| `qwen/qwen3.8-27b` | `ToolCallingAgent` | 15 | 2/15 (13.3%) | 10 | 49.24s / 165.34s | 69,945 / 1,843 / 71,788 | 4,785.9 | 2.07 | 1 / 0 |
| `openai/gpt-oss-20b` | `CodeAgent` | 4 | 0/4 (0.0%) | 4 | 4.10s / 8.40s | 0 / 0 / 0 | 0.0 | 1.00 | 0 / 0 |
| `openai/gpt-oss-20b` | `ToolCallingAgent` | 4 | 0/4 (0.0%) | 4 | 42.51s / 101.96s | 25,850 / 766 / 26,616 | 6,654.0 | 2.75 | 0 / 0 |

![Sentry AI Agents Overview showing total runs, latency, token usage, and estimated cost](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/01_sentry_ai_agents_overview.png)

Across all 24h project runs captured in Sentry Dashboards (`01`–`03`), Sentry tracked **`317` LLM calls**, **`746,400` total tokens** (including **`150,272` cached input tokens** and **`23.1K` reasoning output tokens**), **`432` tool calls**, and **`$0.263` total estimated cost**. In **Model Details**, Sentry broke down not only raw prompt/completion volume and **Estimated Cost**, but also **Cached Input Tokens** and **Reasoning Output Tokens** — revealing why `openai/gpt-oss-120b` averaged `910.8` output tokens/turn (heavy reasoning overhead on retry loops) while `qwen/qwen3.8-27b` kept failing mid-generation on Groq's output-per-minute ceiling.

![Sentry AI Agents Model Details comparing gpt-oss-120b, qwen3.8-27b, and gpt-oss-20b](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/02_sentry_models_details.png)

![Sentry AI Agents Tool Details showing python_interpreter and API tool latency and error rates](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/03_sentry_tools_details.png)

Yet when `CodeAgent` didn't hit infrastructure walls, Sentry's nested trace waterfall showed its superpower vividly. On **`B01`** (comparing 5 PyPI packages for highest `release_count`), `openai/gpt-oss-120b` (`CodeAgent`, trace `fe91c62065484d65aa1d33607e5bee38`) finished in **1 step, 3,197 tokens, and 15.422s (PASS)** by looping over all 5 PyPI calls inside a single `python_interpreter` span. Meanwhile, `ToolCallingAgent` on the same task (`gpt-oss-20b`, trace `50e20f7c05bc435fa48f595c2901f032`) burned **16,071 tokens over 111.016s** stuffing raw JSON into chat history before dying with `HTTP 413`.

![Nested 3-level CodeAgent trace waterfall on B01 showing python_interpreter and 5 PyPI child spans](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/04_trace_b01_codeagent_waterfall.png)

---

## What Went Wrong

Without span-level tracing, a 22% baseline pass rate looks like "open-weight models are bad at agents." **Sentry proved that was false.** Inspecting failing spans and Sentry Issues surfaced **5 exact, fixable engineering bugs**:

| # | Root Cause Caught in Sentry | V1 Count (77 turns) | Representative Trace ID / Issue |
|---|---|---:|---|
| 1 | **Raw JSON Payload Bloat (`HTTP 413 ITPM/TPM`)** — PyPI returned `7,634 B` per package; npm `4,730 B`; Open-Meteo 72-hour arrays `2,642 B`. Multi-item tasks blew past Groq's `7K ITPM` / `8K TPM` ceiling. | **17** (9 ITPM + 8 TPM) | `50e20f7c05bc435fa48f595c2901f032` (`gpt-oss-20b B01`), `0db950470c724e3e90d804357fdf8af0` (`qwen B01`) |
| 2 | **Unbounded Output Budget (`HTTP 429 OTPM 1000`)** — Groq enforces a `1,000` output-tokens-per-minute cap on `qwen/qwen3.8-27b`. Without `max_tokens`, Qwen aborted on Step 1 before emitting a single tool call. | **13** | `afecc4f2d4ae4fdabe8852792e03ea11` (`qwen3.8-27b CodeAgent B01`) |
| 3 | **Tool-Choice Impedance Mismatch (`HTTP 400`)** — `smolagents` hardcodes `tool_choice="required"` in `ToolCallingAgent` (crashing `gpt-oss-*` whenever it answers in plain text), while `gpt-oss-20b` leaked native tool calls in `CodeAgent` (`Tool choice is none`). | **14** (7 required + 7 none) | `100%` of `gpt-oss-20b CodeAgent` and `5/6` of `gpt-oss-120b ToolCallingAgent` |
| 4 | **Hallucinated Tool Names & Malformed Args (`HTTP 400`)** — Qwen invented nonexistent tool names like `'get_weather.Forecast'`, `'final_content'`, and `'final Anda'`. | **6** | `8171fda3449b4a4f8717bc41f2533885` (`qwen3.8-27b ToolCallingAgent B05`) |
| 5 | **Sandbox Friction & Parse Retry Spirals** — Unauthorized `import statistics`/`re`, unclosed `<code>` blocks, and verbose `print()` logs triggered multi-step retry spirals burning up to **30,232 tokens** in a single turn. | **13** step errors (`7` parse + `6` interpreter) + `1` max-steps | `6c39a3d3deec4b0b9a486bf8b7eb3260` (`C02`, 30.2K tok), `8b598cbad1d343bf93e33b76d7795229` (`A03`, 20.5K tok), Issue **`SENTRY-SMOLAGENTS-3`** |

![Failing V1 traces showing a 30.2K token retry spiral and an HTTP 413 payload bloat crash](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/05_trace_v1_failures_side_by_side.png)

![Sentry Issue SENTRY-SMOLAGENTS-3 linking InterpreterError directly to the failing python_interpreter span](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/06_sentry_issue_interpreter_error.png)
*`SENTRY-SMOLAGENTS-3` grouped 3 recurring `InterpreterError` events across releases (showing `mechanism: smolagents`, `handled: true`, and the `In App` frame at `sentry_smolagents/integration.py:1103` — proving handled sandbox errors are captured without breaking `smolagents`'s Step-2 self-recovery loop).*

---

## How I Fixed It (`v2.0-optimized`)

Every fix in `v2.0-optimized` maps 1-to-1 to a root cause above — verified by `22/22` passing unit tests and tagged with custom span attributes (`smolagents.optimization_profile`, `smolagents.v2_max_tokens`, `smolagents.routed_by`, `smolagents.routed_agent_type`):

1. **Fix #1 — Tool Output Projection (`tools.py`, `mode="v2"`):** Projected external API responses into compact, task-faithful schemas while keeping `read_oss_audit_csv` raw for fair messy-data testing. Live payload measurement across all 6 tool calls dropped from **19,935 B → 4,187 B (-79.0% overall; -87.0% across the 5 external APIs)**:
   - `get_pypi_package_info('sentry-sdk')`: `7,634 B → 206 B` (**-97.3%**)
   - `get_npm_package_info('zod')`: `4,730 B → 215 B` (**-95.5%**)
   - `get_weather_forecast(Tokyo, 3d)`: `2,642 B → 354 B` (**-86.6%** — `daily` + computed `hourly_summary`)
   - `get_hn_stories(limit=5)`: `2,687 B → 1,382 B` (**-48.6%** — normalized `has_url`, stripped `kids` arrays)
   - `get_hn_item(8863)`: `424 B → 212 B` (**-50.0%**)
2. **Fix #2 — Provider-Aware Output Budget (`V2ModelAdapter`):** Automatically caps `max_tokens=800` for `qwen/qwen3.8-27b` (safely below Groq's `1,000 OTPM` wall) and records `smolagents.v2_max_tokens=800` on the `gen_ai.chat` span without creating duplicate spans.
3. **Fix #3 — Tool-Choice Impedance Guard (`V2ModelAdapter` + V2 instructions):** Switches `ToolCallingAgent` from `tool_choice="required"` to `tool_choice="auto"`, and when a model returns a complete plain-text final answer without a tool call, strips any `<think>` prefix and wraps it into a valid `final_answer` tool call (`smolagents.v2_plain_text_fallback=True`). For `CodeAgent`, strips all tool parameters and injects strict Python-only `<code>...</code>` rules.
4. **Fix #4 — CodeAgent Sandbox Hardening:** Pre-authorizes `["json", "re", "math", "statistics", "datetime", "csv", "io"]` and caps `max_print_outputs_length=2000`.
5. **Fix #5 — `AdaptiveAgentRouter`:** Transparent rule-based router: routes code-incompatible small models (`gpt-oss-20b`) and `simple_lookup` tasks to `ToolCallingAgent` (V2), and routes `multi_item_aggregation`, `messy_data_and_edge_cases`, and `multi_turn_conversation` to `CodeAgent` (V2).

### Matched-Pair Results (`v1.0-baseline` vs `v2.0-optimized` — 28 Exact Pairs)

| Model | Agent | Matched Turns | V1 Pass Rate | V2 Pass Rate (Delta) | Err Runs (V1 → V2) | P50 Latency (V1 → V2) | Avg Tokens (V1 → V2) |
|---|---|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | `CodeAgent` | 14 | 7/14 (50.0%) | **12/14 (85.7%, +35.7pp)** | 3 → **0** | 28.11s → **17.274s (-38.5%)** | 9,447.4 → **7,107.4 (-24.8%)** |
| `qwen/qwen3.8-27b` | `CodeAgent` | 10 | 1/10 (10.0%) | **9/10 (90.0%, +80.0pp)** | 9 → **0** | 1.765s* → 40.120s | 1,905.7* → 6,968.4 |
| `openai/gpt-oss-20b` | `ToolCallingAgent` | 4 | 0/4 (0.0%) | **2/4 (50.0%, +50.0pp)** | 4 → **2** | 42.513s → **41.011s (-3.5%)** | 6,654.0* → 8,024.5 |
| **ALL MATCHED PAIRS** | **Combined** | **28** | **8/28 (28.6%)** | **23/28 (82.1%, +53.5pp)** | **16 → 2** | 13.048s* → 30.523s | 6,354.9* → 7,188.8 |

*\*In V1, 9/10 Qwen turns died on Step 1 from `OTPM 1000` (zero execution), making V1's latency/token figures artificially tiny. On `openai/gpt-oss-20b`, V2 **`AdaptiveAgent`** jumped all the way to **4/4 (100.0%)** — rescuing small-model execution from `0%` to `100%`.*

**Root-Cause Elimination (Per-Turn Rate, `V1: 77 turns` → `V2: 32 turns`):**
- `HTTP 429 (OTPM 1000)`: `13/77 (16.9%) → 0/32 (0.0%)` (**-100%**)
- `HTTP 413 (ITPM + TPM bloat)`: `17/77 (22.1%) → 0/32 (0.0%)` (**-100%**)
- `HTTP 400 (Tool choice none/required)`: `14/77 (18.2%) → 0/32 (0.0%)` (**-100%**)
- `Max steps reached`: `1/77 (1.3%) → 0/32 (0.0%)` (**-100%**)
- `HTTP 400 (Tool schema / JSON args)`: `6/77 (7.8%) → 2/32 (6.2%)` *(remaining 2 only on fixed `gpt-oss-20b ToolCallingAgent`; `0/24` on `120b`/`qwen`)*
- `Step-level InterpreterError + AgentParsingError`: `13/77 (16.9%) → 4/32 (12.5%)` overall, and only **`2/32 (6.2%)`** excluding 2 transient upstream SSL `ConnectTimeout` retries that self-recovered (**-63.0%** code/parse error rate per turn)

### Hero Before / After Trace Comparison

| Task (Model) | V1 Baseline Trace | V2 Optimized Trace | Impact |
|---|---|---|---|
| **`A03`** (`gpt-oss-120b CodeAgent`) | `8b598cbad1d343bf93e33b76d7795229` · FAIL (Max steps), 7 steps, `20,476` tok, `126.72s` | `46e819679b5a4a8e87ec9283166d768d` · **PASS**, 1 step, `2,994` tok, `12.678s` | **-85.4% tokens, -90.0% latency** |
| **`C02`** (`gpt-oss-120b CodeAgent`) | `6c39a3d3deec4b0b9a486bf8b7eb3260` · FAIL (parse spiral), 6 steps, `30,232` tok, `97.752s` | `e73594682c73438a99350f5a8a17c99c` · 0 parse err, 1 step, `3,746` tok, `2.968s` | **-87.6% tokens, -97.0% latency** |
| **`B01`** (`qwen3.8-27b CodeAgent`) | `afecc4f2d4ae4fdabe8852792e03ea11` · ERROR (`OTPM 1000`), `0` tok | `cc941a2e9435412fad7d6d6ef4b176c5` · **PASS**, 2 steps, 8 tools, `6,773` tok | **0% → 100% completion** |
| **`B01`** (`gpt-oss-20b` Rescue) | `50e20f7c05bc435fa48f595c2901f032` · ERROR (`HTTP 413`), `16,071` tok, `111.02s` | `ba616823a4e64668aa1a2bfb4ee6cef4` (`Adaptive`) · **PASS**, `15,523` tok, `75.40s` | **Crash → PASS (plain-text fallback)** |

![Side-by-side comparison of Task A03 V1 retry spiral vs V2 single-step pass](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/07_trace_a03_v1_vs_v2.png)

### Production Guardrail: Sentry Spans Metric Monitor

To catch token-burn regressions automatically before they blow through daily budgets, I configured a **Sentry Spans Metric Monitor** (`Smolagents AI Token & Retry Guard`) watching `sum(gen_ai.usage.total_tokens)` filtered to `span.op:gen_ai.chat`, with **Medium Priority `> 6,000`**, **High Priority `> 10,000`**, and **`Resolve <= 6,000`** thresholds wired to Email Alerts. On the 5-minute aggregate timeline, peak burst volume fell by roughly half between the V1 (`>110K` tok/5m) and V2 (`~55K` tok/5m) benchmark batches — and the monitor proved itself live by triggering incident **`SENTRY-SMOLAGENTS-N`** via Email Alert and automatically resolving it (`29min` duration) as soon as volume dropped back `<= 6,000`.

![Sentry Spans Metric Monitor Smolagents AI Token & Retry Guard showing Medium Priority 6K and High Priority 10K thresholds](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/09_sentry_alert_monitor.png)

---

## Putting Hugging Face's "30% Fewer Tokens" Claim on Trial

So does `CodeAgent` actually deliver "~30% fewer tokens" in real life? Based strictly on our real V1 (`77` turns) and V2 (`32` turns) Sentry traces, the answer is **nuanced — it depends heavily on task shape and model capability**:

- **Multi-item aggregation (`B01–B06`) — Claim CONFIRMED (often >30% savings):** `CodeAgent` V2 achieved **6/6 (100%)** on `gpt-oss-120b` (1–3 steps, `B05` in `3,409` tok / 1 step) and **4/4 (100%)** on `qwen/qwen3.8-27b` (`7,390.5` avg tok / 2.0 steps). By contrast, `ToolCallingAgent` / `AdaptiveAgent` on `gpt-oss-20b` needed **5.5–6.0 steps** and **`12,665–15,513` tokens** for `B01–B02` because each tool response accumulates in message history — giving `CodeAgent` a **~30–52% token advantage** and **2–3× fewer steps**.
- **Simple single-tool lookups (`A01–A06`) — Roughly break-even:** `gpt-oss-120b CodeAgent` averaged `4,514.5` tok (`1.5` steps) vs `gpt-oss-20b AdaptiveAgent (ToolCallingAgent)` at `4,543.0` tok (`2.0` steps). `CodeAgent`'s larger Python system prompt offsets its step savings when only 1 tool call is needed.
- **Small open-weight models (`openai/gpt-oss-20b`) — Claim REVERSES:** `CodeAgent` failed **100% (0/4)** on `gpt-oss-20b` due to native tool-call leakage (`HTTP 400 Tool choice is none`). Routing small models through `AdaptiveAgentRouter` to V2 `ToolCallingAgent` lifted accuracy from **0% → 100% (4/4)**.

> **Quota Transparency Note:** Groq Free Tier enforces a rolling 24-hour `200,000 TPD` limit per model. Both `gpt-oss-120b` (after 14 V2 turns) and `qwen/qwen3.8-27b` (after 10 V2 turns) hit that shared rolling window with `v1.0-baseline` and stopped cleanly via our fail-fast TPD guard — leaving V2 `ToolCallingAgent` and `D02` turns for those two models queued for `--resume` once the 24h rolling window resets. Every figure reported here is 100% real and unedited.

---

## Bonus

### 1. Multi-Turn Conversations (`gen_ai.conversation.id`)
Every multi-turn benchmark thread binds a shared `gen_ai.conversation.id` via `smolagents_trace_context(...)` while setting `reset=False` across turns and tracking per-turn `smolagents.turn_steps` separately from `smolagents.memory_steps_total`. In Sentry's **Explore → Agents → Conversations** view, both our smoke-test thread (`smoke-conv-5129d1c8e0b8`) and our 3-turn npm comparison benchmark **`D02`** (`v1.0-baseline-D02-code-52036799`, **3/3 PASS** on `qwen/qwen3.8-27b` across traces `cb93df9fc7a84e75be15349e2705b983`, `d17386a816b547a385309725d472f7f6`, and `50abcff3706346e58f1721133fe9ba09`) appear grouped as a unified conversation timeline with per-turn prompts, answers, and token growth.

![Sentry Conversations view grouping 3 turns of D02 under v1.0-baseline-D02-code-52036799](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/08_sentry_conversations_d02.png)

### 2. Broken Tool Calls Caught & Fixed
Sentry captured all three distinct failure surfaces of agent tool calling:
- **Sandbox execution crashes:** Linked directly to Sentry Issue **`SENTRY-SMOLAGENTS-3`** (`InterpreterError` inside `execute_tool python_interpreter`, e.g., unauthorized imports and `KeyError`), cut code/parse error rate by **-63.0%** per turn (excluding transient network SSL timeouts) via Fix #4.
- **Hallucinated tool names:** Trace `8171fda3449b4a4f8717bc41f2533885` caught Qwen attempting to invoke `'get_weather.Forecast'` instead of `'get_weather_forecast'`.
- **Provider tool-choice mismatch:** 14 `HTTP 400 Tool choice is none/required` crashes eliminated **-100%** via Fix #3's `tool_choice="auto"` + plain-text `final_answer` fallback.

### 3. Wasted Tokens Eliminated
Two concrete token drains jumped straight off Sentry's trace timelines:
- **Retry spirals:** On `C02`, `gpt-oss-120b` burned **30,232 tokens** over 6 steps (`6c39a3d3deec4b0b9a486bf8b7eb3260`) fighting parse errors — slashed to **3,746 tokens (-87.6%)** in 1 step (`e73594682c73438a99350f5a8a17c99c`). On `A03`, a 7-step spiral burning **20,476 tokens** (`8b598cbad1d343bf93e33b76d7795229`) dropped to **2,994 tokens (-85.4%)** and flipped FAIL → PASS (`46e819679b5a4a8e87ec9283166d768d`).
- **API payload bloat:** Projecting raw PyPI JSON from `7,634 B → 206 B` (**-97.3%**) and 5 external APIs overall by **-87.0%** completely eliminated all 17 `HTTP 413` token-overflow crashes.

---

## Demo

![Live FastAPI Web Demo UI showing Playground and Benchmark Analytics tabs](https://raw.githubusercontent.com/diepr33r/sentry-smolagents/main/docs/screenshots/10_web_demo_ui.png)


{% embed https://www.youtube.com/watch?v=kYRzI7dv-xM %}

{% embed https://github.com/diepr33r/sentry-smolagents %}

- **GitHub Repository (MIT):** `https://github.com/diepr33r/sentry-smolagents`
- **Demo Video (3m20s):** `https://www.youtube.com/watch?v=kYRzI7dv-xM`
- **Run Locally:** `pip install -e .` → `.venv\Scripts\python.exe scripts\run_web_demo.py` → open `http://127.0.0.1:8000` (and run `pytest -v` for all 22 automated tests).

## Open-Source Credits & Attribution

All tracing integration code (`src/sentry_smolagents/`), benchmark tooling, deterministic evaluator, V2 optimizations, and FastAPI UI were written originally for this challenge, building upon these open-source projects and public APIs:
- [Sentry Python SDK (`sentry-sdk`)](https://github.com/getsentry/sentry-python) (MIT) · [Hugging Face `smolagents`](https://github.com/huggingface/smolagents) (Apache-2.0) · [OpenAI Python SDK](https://github.com/openai/openai-python) (Apache-2.0)
- [FastAPI](https://github.com/fastapi/fastapi) (MIT) · [Uvicorn](https://github.com/encode/uvicorn) (BSD-3-Clause) · [HTTPX](https://github.com/encode/httpx) (BSD-3-Clause) · [pytest](https://github.com/pytest-dev/pytest) (MIT)
- Inference & Live Data APIs: [Groq Cloud](https://groq.com), [PyPI JSON API](https://warehouse.pypa.io/api-reference/json.html), [npm Registry & Downloads API](https://github.com/npm/registry), [Open-Meteo](https://open-meteo.com/), and [Hacker News Firebase API](https://github.com/HackerNews/API).
- UI Polish Methodology: [`unslop`](https://github.com/heydamir/unslop) by Damir Sokolovsky (`@heydamir`, CC BY 4.0) used to refine the FastAPI Web Demo workbench styling.
