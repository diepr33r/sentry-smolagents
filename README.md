# sentry-smolagents

**First-class Sentry AI Agent Tracing (`gen_ai.*`) integration, reproducible real-API benchmark harness, trace-driven V2 optimizations, and live FastAPI demo UI for [Hugging Face `smolagents`](https://github.com/huggingface/smolagents).**

Built for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02) (`sentry-smolagents v0.2.1`, pinned to `sentry-sdk>=3.1.0,<4.0.0` and `smolagents>=1.26.0,<2.0.0`).

---

## Why This Project Exists

Sentry (`sentry-sdk 3.1.0`) ships native AI Agent Monitoring integrations for LangChain, LangGraph, OpenAI Agents, Pydantic AI, LiteLLM, and Google GenAI — **but had no native integration for Hugging Face `smolagents`** (`HuggingfaceHubIntegration` only traces `InferenceClient` HTTP calls, not `smolagents`'s multi-step agent loop, `LocalPythonExecutor`, or nested tool calls).

`sentry-smolagents` fills that gap with a drop-in `SmolagentsIntegration` that emits full OpenTelemetry/Sentry GenAI span trees (including **nested tool calls executed inside `CodeAgent`'s Python sandbox**), prevents double `gen_ai.chat` tracing when `OpenAIServerModel` wraps the OpenAI client, and groups multi-turn memory sessions via `gen_ai.conversation.id`.

Using **133 clean live-API runs** (`77` `v1.0-baseline` + `56` `v2.0-optimized`) across **3 open-weight models on Groq** (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) and **5 zero-key live APIs**, we diagnosed 5 concrete failure modes in `v1.0-baseline` and built `v2.0-optimized` — lifting **44 exact matched-pair pass rates from 22.7% to 77.3% (+54.6pp)** (`75.0%` / `42/56` across all clean V2 turns), slashing **Wasted Tokens from 62.6% to 18.3%** (**Tokens/PASS -60.9%**, estimated **`$/PASS` -55.8%**), eliminating **100%** of `HTTP 429 OTPM`, `HTTP 413 TPM/ITPM`, `HTTP 400 tool_choice`, and `Max steps` failures, and showing that Hugging Face's *"~30% fewer steps"* claim holds on sequential models (`gpt-oss-120b`) and breaks down on native parallel tool callers (`qwen/qwen3.8-27b`).

---

### Demo Video & Visual Highlights

- **2m58s Walkthrough Video (YouTube):** https://www.youtube.com/watch?v=Kvhip8Z3GfI
- **Public Repository:** https://github.com/diepr33r/sentry-smolagents


![3-level nested CodeAgent waterfall on Task B01](docs/screenshots/04_trace_b01_codeagent_waterfall.png)
![In-Sentry Release Comparison v1.0-baseline vs v2.0-optimized](docs/screenshots/11_sentry_releases_v1_vs_v2.png)
![Sequential vs Parallel ToolCallingAgent Reversal in Sentry](docs/screenshots/12_trace_same_model_v2_reversal.png)
![Live FastAPI Web Demo UI](docs/screenshots/10_web_demo_ui.png)

---

## Architecture & Span Hierarchy

```mermaid
flowchart TD
    App["Your App / Benchmark / FastAPI Demo"] --> Ctx["smolagents_trace_context(conversation_id, metadata)"]
    Ctx --> Root["Span: gen_ai.invoke_agent<br/>op=gen_ai.invoke_agent · origin=auto.ai.smolagents<br/>attrs: smolagents.agent_type, turn_steps, routed_by"]

    Root --> Chat["Span: gen_ai.chat<br/>_AgentFrameworkChatGenerationContext<br/>(suppresses duplicate OpenAIIntegration span)<br/>attrs: gen_ai.usage.*, smolagents.v2_max_tokens"]

    Root --> PyExec["Span: gen_ai.execute_tool python_interpreter<br/>(CodeAgent sandbox execution)"]
    PyExec --> NestedTool1["Span: gen_ai.execute_tool get_pypi_package_info"]
    PyExec --> NestedTool2["Span: gen_ai.execute_tool get_weather_forecast"]

    Root --> DirectTool["Span: gen_ai.execute_tool get_npm_package_info<br/>(ToolCallingAgent JSON tool call)"]

    Chat --> Sentry["Sentry AI Agent Monitoring<br/>Dashboards · Trace Explorer · Conversations · Spans Alerts"]
    PyExec --> Sentry
    DirectTool --> Sentry
```

### Key Tracing Guarantees
- **3-level nested span hierarchy:** Captures `gen_ai.invoke_agent` → `gen_ai.chat`, `gen_ai.execute_tool python_interpreter`, and every `Tool` invoked inside the sandboxed Python code (even across Windows `LocalPythonExecutor` timeout worker threads via segment-indexed metrics registries).
- **Zero duplicate `gen_ai.chat` spans:** Wraps model generation inside Sentry SDK 3.1.0's `_AgentFrameworkChatGenerationContext` so `OpenAIIntegration` does not emit a second overlapping chat span.
- **No token double-counting:** Per-turn rollups are recorded under `smolagents.*` while standard `gen_ai.usage.*` lives strictly on child `gen_ai.chat` spans.
- **Multi-turn Conversations:** Context manager `smolagents_trace_context(conversation_id=...)` attaches `gen_ai.conversation.id`, `gen_ai.input.messages`, and `gen_ai.user.message` for Sentry's **Conversations** view.

---

## 2-Minute Quickstart

### 1. Install
Windows PowerShell 5.1:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
```env
SENTRY_DSN=https://<key>@<org>.ingest.us.sentry.io/<project_id>
GROQ_API_KEY=gsk_...
SENTRY_ORG_SLUG=your-sentry-org-slug
SENTRY_ENVIRONMENT=dev
SENTRY_RELEASE=v2.0-optimized
```

### 3. Instrument Any `smolagents` Agent in 5 Lines
```python
import os
import sentry_sdk
from smolagents import CodeAgent, OpenAIServerModel
from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    integrations=[SmolagentsIntegration()],
)

model = OpenAIServerModel(
    model_id="openai/gpt-oss-120b",
    api_base="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)
agent = CodeAgent(tools=[], model=model, name="my_code_agent")

with smolagents_trace_context(conversation_id="session-001"):
    print(agent.run("Compute the first 10 Fibonacci numbers in Python."))

sentry_sdk.flush(timeout=10.0)
```

---

## Live Web Demo UI

Launch the single-command FastAPI dashboard (no Node/npm build required):
```powershell
.venv\Scripts\python.exe scripts\run_web_demo.py
```
Open **http://127.0.0.1:8000** for two tabs:
1. **Live Playground:** Pick a hero benchmark task (`B01`, `B05`, `C02`, `D02`) or enter any custom prompt, run any V1/V2 mode or **Compare V1 vs V2 Side-by-Side**, track multi-turn `conversation_id`, and click **Open in Sentry ↗** next to every Trace ID.
2. **Benchmark Analytics:** Dynamically loads real CSV/JSONL checkpoints from `results/v1.0-baseline/` and `results/v2.0-optimized/` (zero hardcoded numbers).

---

## Reproducible Benchmark Results (`v1.0-baseline` vs `v2.0-optimized`)

All numbers below come directly from [results/v1.0-baseline/summary.md](results/v1.0-baseline/summary.md), [results/v2.0-optimized/summary.md](results/v2.0-optimized/summary.md), and [results/v1_vs_v2_comparison.md](results/v1_vs_v2_comparison.md) (100% live APIs: PyPI, npm, Open-Meteo, Hacker News Firebase, and real messy CSV `data/oss_packages_audit.csv`; zero mocks).

### Matched-Pair Improvement, Token & Estimated Cost Efficiency (44 Exact Pairs)

*Raw per-turn averages rose on matched pairs (`+32.8%` tokens, `+25.7%` P50 latency) because 29/44 V1 turns crashed cheaply on Step 1; fair PASS-only and cost-per-pass metrics below capture true efficiency. Estimated costs use Sentry Model Details catalog rates (`gpt-oss-120b` `$0.24/$0.60`, `qwen3.8-27b` `$0.50/$1.80`, `gpt-oss-20b` `$0.15/$0.50` per 1M in/out tokens; not billed Groq free-tier spend).*

| Scope (V1 → V2) | Turns | V1 → V2 Pass Rate | Err Runs | Wasted Tok % | Tokens / PASS | PASS-only Tok | Est. $/10K PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Clean Turns** (`77` → `56`) | 77 → 56 | 22.1% → **75.0% (+52.9pp)** | 50 → **11** | 55.3% → **19.0%** | 24,537 → **10,448 (-57.4%)** | 10,969 → **8,466** | $93.39 → **$34.88 (-62.6%)** |
| **ALL MATCHED PAIRS** | **44** | **22.7% → 77.3% (+54.6pp)** | **29 → 7** | **62.6% → 18.3%** | **23,529 → 9,189 (-60.9%)** | **8,809 → 7,504** | **$78.47 → $34.66 (-55.8%)** |
| `openai/gpt-oss-120b` · `CodeAgent` | 14 | 50.0% → **85.7% (+35.7pp)** | 3 → **0** | 55.0% → **9.8%** | 18,895 → **8,292 (-56.1%)** | 8,495 → **7,477** | $53.30 → **$23.20** |
| `openai/gpt-oss-120b` · `ToolCallingAgent` | 6 | 0.0% → **33.3% (+33.3pp)** | 6 → 4 | 100.0% → **42.7%** | n/a → 27,302 | n/a → 15,652 | n/a → $69.56 |
| `qwen/qwen3.8-27b` · `CodeAgent` | 10 | 10.0% → **90.0% (+80.0pp)** | 9 → **0** | 60.0% → **13.6%** | 19,057 → **7,743 (-59.4%)** | 7,614 → **6,688** | $103.01 → **$44.94** |
| `qwen/qwen3.8-27b` · `ToolCallingAgent` | 10 | 20.0% → **90.0% (+70.0pp)** | 7 → **1** | 52.7% → **0.0%** | 22,229 → **6,282 (-71.7%)** | 10,504 → **6,282** | $116.59 → **$33.79** |
| `openai/gpt-oss-20b` · `ToolCallingAgent` | 4 | 0.0% → **50.0% (+50.0pp)** | 4 → **2** | 100.0% → **45.8%** | n/a → 16,049 | n/a → 8,695 | n/a → $26.14 |

*\*Separately, `AdaptiveAgentRouter` avoids the incompatible `gpt-oss-20b CodeAgent` path (`0/4` in V1 due to `HTTP 400 Tool choice is none`) by routing to V2 `ToolCallingAgent`. Across 2 runs of those 4 tasks (`2/4` direct + `4/4` via router), V2 `ToolCallingAgent` on `gpt-oss-20b` scored **6/8 (75.0%)** — the gap between `2/4` and `4/4` reflects single-trial LLM JSON tool-call variance on `n=4`, not the router outperforming `ToolCallingAgent`.*

### Controlled Same-Model V2 Head-to-Head (`CodeAgent` vs `ToolCallingAgent`, 24 Exact Pairs)

*All deltas oriented as `Code vs Tool` (`negative = CodeAgent lower`). Statistical checks use exact two-sided Paired Sign Tests & 95% Bootstrap CIs (2,000 resamples, `seed=42`).*

| Model | Paired | Code Pass | Tool Pass | Code/Tool Err | Code vs Tool Steps | Code vs Tool Avg Tok | Tool/LLM Call & Avg Out Tok | Verdict on "~30% Fewer Steps" |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `openai/gpt-oss-120b` | 14 | **12/14 (85.7%)** | 6/14 (42.9%) | **0 / 8** | 2.07 vs 4.71 (**-56.1%**, `p=0.001`) | 7,107 vs 10,064 (**-29.4%**) | Code `2.69` / `787` vs Tool `0.64` / `448` | **Confirmed** (`-56.1%` steps & `-29.4%` avg tok cleanest; Est. `$23.20` vs `$60.12`/10K amplified by Tool schema errors) |
| `qwen/qwen3.8-27b` | 10 | 9/10 (90.0%) | 9/10 (90.0%) | **0 / 1** | 2.10 vs 2.00 (**+5.0%**, `p=1.0`) | 6,968 vs **5,653** (**+23.3%**, `p=0.0215`) | Code `2.71` / `431` vs Tool `1.60` / `165` | **Breaks Down** (step parity `p=1.0`; Tool wins tok/`$` via 4-way fan-out & 2.6× less output; `n=10`, CI `[+2, +2,745]`) |
| **ALL PAIRED** | **24** | **21/24 (87.5%)** | **15/24 (62.5%)** | **0 / 9** | **2.08 vs 3.58 (-41.9%, `p=0.0129`)** | **7,050 vs 8,226 (-14.3%)** | Code `2.70` / `638` vs Tool `0.86` / `330` | **Tokens/PASS: 8,057 vs 13,162 (-38.8%)** |

### Root-Cause Elimination (5 Trace-Driven Fixes · Per-Turn Rate)

| Root Cause Observed in Sentry | Fix in `v2.0-optimized` | V1 (77 turns) | V2 (56 turns) | Per-Turn Rate Delta |
|---|---|---:|---:|---:|
| `HTTP 429 (OTPM 1000)` | Fix #2: `V2ModelAdapter` (`max_tokens=800` for Qwen 3.8) | 13/77 (16.9%) | **0/56 (0.0%)** | **-100%** |
| `HTTP 413 (ITPM + TPM bloat)` | Fix #1: Tool Output Projection (**-87.0%** across 5 external APIs; PyPI **-97.3%**) | 17/77 (22.1%) | **0/56 (0.0%)** | **-100%** |
| `HTTP 400 (Tool choice none/required)` | Fix #3: `tool_choice="auto"` + plain-text `final_answer` fallback + CodeAgent prompt guard | 14/77 (18.2%) | **0/56 (0.0%)** | **-100%** |
| `Max steps reached` | Fixes #1 + #3 + #4 | 1/77 (1.3%) | **0/56 (0.0%)** | **-100%** |
| `Wrong answer (eval failed)` | All V2 fixes | 9/77 (11.7%) | **3/56 (5.4%)** | **-54.2%** |
| `HTTP 400 (Tool schema / hallucinated tool names)` | Fix #3 + Fix #5 Adaptive routing | 6/77 (7.8%) | 11/56 (19.6%)* | +152.1%* |

*\*Adding 14 `gpt-oss-120b ToolCallingAgent` V2 turns exposed 8 schema/hallucinated-tool errors (`'answer'`, `'json'`, `filter_category: null`) that were previously masked in V1 by Step-1 `tool_choice="required"` crashes (`CodeAgent` had `0/24` such errors across `120b`/`qwen`).*

---

## Running Tests & Benchmarks

Run the full offline test suite (22 unit & integration tests with Sentry in-memory transport + FastAPI `TestClient`):
```powershell
.venv\Scripts\python.exe -m pytest -v
```

Run reproducible benchmarks with pacing, 429 retry/backoff, TPD fail-fast, and JSONL checkpoint `--resume`:
```powershell
# Probe live Groq rate-limit headers
.venv\Scripts\python.exe scripts\probe_groq_limits.py

# Run V2 benchmark (resumable)
.venv\Scripts\python.exe scripts\run_benchmark.py `
  --release v2.0-optimized --environment benchmark --tool-mode v2 `
  --models openai/gpt-oss-120b --agents code,tool,adaptive `
  --preset core24 --delay-sec 10.0 --resume

# Summarize & compare V1 vs V2
.venv\Scripts\python.exe scripts\summarize_results.py results\v2.0-optimized\runs.jsonl
.venv\Scripts\python.exe scripts\compare_v1_v2.py
```

---

## Project Layout

```text
├── src/sentry_smolagents/
│   ├── integration.py             # SmolagentsIntegration (gen_ai.* spans, zero double-chat)
│   ├── benchmark/
│   │   ├── tools.py               # 5 real zero-key APIs + messy CSV (V1 raw & V2 projected)
│   │   ├── tasks.py               # 40-turn benchmark (28 single-turn + 4x3 multi-turn)
│   │   ├── evaluator.py           # Deterministic ground-truth evaluator (zero LLM judge)
│   │   └── v2_optimizations.py    # V2ModelAdapter, sandbox hardening, AdaptiveAgentRouter
│   └── web/
│       ├── app.py                 # FastAPI backend (/api/tasks, /api/results, /api/run)
│       └── static/index.html      # Sentry-themed Live Playground & Analytics UI
├── scripts/
│   ├── run_benchmark.py           # Resumable benchmark CLI with TPD fail-fast
│   ├── summarize_results.py       # Markdown + CSV P50/P95/token/error aggregator
│   ├── compare_v1_v2.py           # Matched-pair scientific V1 vs V2 comparator
│   ├── run_web_demo.py            # Single-command Uvicorn launcher
│   └── probe_groq_limits.py       # Live Groq RPM/TPM header inspector
├── data/oss_packages_audit.csv    # Real messy dataset (N/A, commas, 'k' suffixes, blanks)
├── results/                       # Real JSONL checkpoints, summaries & V1 vs V2 reports
├── docs/screenshots/              # Real Sentry & Web Demo screenshots
├── tests/                         # 22 passing pytest tests
├── SUBMISSION_DEVTO.md            # DEV.to challenge submission post
└── LICENSE                        # MIT License
```

---

## Open-Source Credits & Attribution

This project builds on and gratefully credits:
- [Sentry Python SDK (`sentry-sdk`)](https://github.com/getsentry/sentry-python) (MIT) — AI Agent Monitoring, `_AgentFrameworkChatGenerationContext`, and `gen_ai.*` span conventions.
- [Hugging Face `smolagents`](https://github.com/huggingface/smolagents) (Apache-2.0) — `CodeAgent`, `ToolCallingAgent`, `LocalPythonExecutor`, and `OpenAIServerModel`.
- [OpenAI Python SDK](https://github.com/openai/openai-python) (Apache-2.0), [FastAPI](https://github.com/fastapi/fastapi) (MIT), [Uvicorn](https://github.com/encode/uvicorn) (BSD-3-Clause), [HTTPX](https://github.com/encode/httpx) (BSD-3-Clause), [pytest](https://github.com/pytest-dev/pytest) (MIT).
- Public APIs & Inference: [Groq Cloud](https://groq.com) (open-weight inference), [PyPI JSON API](https://docs.pypi.org/api/json/), [npm Registry & Downloads API](https://github.com/npm/registry), [Open-Meteo Weather API](https://open-meteo.com/), and [Hacker News Firebase API](https://github.com/HackerNews/API).
- UI Polish Methodology: [`unslop`](https://github.com/heydamir/unslop) by Damir Sokolovsky (`@heydamir`, CC BY 4.0) used to refine the FastAPI Web Demo workbench UI.

Licensed under the [MIT License](LICENSE).
