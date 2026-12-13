# sentry-smolagents

**First-class Sentry AI Agent Tracing (`gen_ai.*`) integration, reproducible real-API benchmark harness, trace-driven V2 optimizations, and live FastAPI demo UI for [Hugging Face `smolagents`](https://github.com/huggingface/smolagents).**

Built for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02) on `sentry-sdk 3.1.0` and `smolagents 1.26.0`.

---

## Why This Project Exists

Sentry ships official AI Agent Monitoring integrations for OpenAI, Anthropic, LangGraph, Pydantic AI, CrewAI, and Google GenAI — **but had no native integration for Hugging Face `smolagents`**.

`sentry-smolagents` fills that gap with a drop-in `SmolagentsIntegration` that emits full OpenTelemetry/Sentry GenAI span trees (including **nested tool calls executed inside `CodeAgent`'s Python sandbox**), prevents double `gen_ai.chat` tracing when `OpenAIServerModel` wraps the OpenAI client, and groups multi-turn memory sessions via `gen_ai.conversation.id`.

Using those real production traces across **3 open-weight models on Groq** (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) and **5 zero-key live APIs**, we diagnosed 5 concrete failure modes in `v1.0-baseline` and built `v2.0-optimized`, lifting matched-pair pass rate from **28.6% to 82.1% (+53.5pp)** and eliminating **100%** of `HTTP 429 OTPM`, `HTTP 413 TPM/ITPM`, and `HTTP 400 tool_choice` crashes.

---

### Demo Video & Visual Highlights

- **3m20s Walkthrough Video (YouTube):** https://www.youtube.com/watch?v=kYRzI7dv-xM
- **Public Repository:** https://github.com/diepr33r/sentry-smolagents


![3-level nested CodeAgent waterfall on Task B01](docs/screenshots/04_trace_b01_codeagent_waterfall.png)
![Before vs After Task A03 V1 vs V2](docs/screenshots/07_trace_a03_v1_vs_v2.png)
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

### Matched-Pair Improvement (28 Exact Same Model × Agent × Task Turns)

| Model | Agent | Matched Turns | V1 Pass Rate | V2 Pass Rate (Delta) | Err Runs (V1 → V2) | P50 Latency (V1 → V2) | Avg Tokens (V1 → V2) |
|---|---|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | `CodeAgent` | 14 | 7/14 (50.0%) | **12/14 (85.7%, +35.7pp)** | 3 → **0** | 28.11s → **17.274s (-38.5%)** | 9,447.4 → **7,107.4 (-24.8%)** |
| `qwen/qwen3.8-27b` | `CodeAgent` | 10 | 1/10 (10.0%) | **9/10 (90.0%, +80.0pp)** | 9 → **0** | 1.765s* → 40.120s | 1,905.7* → 6,968.4 |
| `openai/gpt-oss-20b` | `ToolCallingAgent` | 4 | 0/4 (0.0%) | **2/4 (50.0%, +50.0pp)** | 4 → **2** | 42.513s → **41.011s (-3.5%)** | 6,654.0* → 8,024.5 |
| **Combined Matched** | **All** | **28** | **8/28 (28.6%)** | **23/28 (82.1%, +53.5pp)** | **16 → 2** | 13.048s* → 30.523s | 6,354.9* → 7,188.8 |

*\*In V1, 9/10 `qwen3.8-27b` turns crashed on Step 1 (`HTTP 429 OTPM 1000`), while 4/4 `gpt-oss-20b ToolCallingAgent` turns failed mid-run (`HTTP 413 TPM` / `tool_choice`), making V1 averages artificially skewed. Additionally, `openai/gpt-oss-20b` with V2 `AdaptiveAgent` achieved **4/4 (100.0%)** — rescuing small-model execution from 0% to 100%.*

> **Groq Free Tier Quota Transparency:** Because Groq Free Tier enforces a rolling 24-hour `200,000 TPD` limit per model, `v1.0-baseline` collected 77 clean turns and `v2.0-optimized` collected 32 clean turns (with fail-fast TPD handling preventing false error records). Remaining turns can be resumed seamlessly via `--resume` once the rolling 24h window clears.

### Root-Cause Elimination (5 Trace-Driven Fixes · Per-Turn Rate)

| Root Cause Observed in Sentry | Fix in `v2.0-optimized` | V1 (77 turns) | V2 (32 turns) | Per-Turn Rate Delta |
|---|---|---:|---:|---:|
| `HTTP 429 (OTPM 1000)` | Fix #2: `V2ModelAdapter` (`max_tokens=800` for Qwen 3.8) | 13/77 (16.9%) | **0/32 (0.0%)** | **-100%** |
| `HTTP 413 (ITPM + TPM bloat)` | Fix #1: Tool Output Projection (**-87.0%** across 5 external APIs; PyPI **-97.3%**) | 17/77 (22.1%) | **0/32 (0.0%)** | **-100%** |
| `HTTP 400 (Tool choice none/required)` | Fix #3: `tool_choice="auto"` + plain-text `final_answer` fallback + CodeAgent prompt guard | 14/77 (18.2%) | **0/32 (0.0%)** | **-100%** |
| `Max steps reached` | Fixes #1 + #3 + #4 | 1/77 (1.3%) | **0/32 (0.0%)** | **-100%** |
| `HTTP 400 (Tool schema / JSON args)` | Fix #3: Strict schema instructions + Fix #5 Adaptive routing | 6/77 (7.8%) | **2/32 (6.2%)** *(0/24 on `120b`/`qwen`)* | -20.5% |
| Step-level `InterpreterError` + `AgentParsingError` | Fix #4: Expanded authorized imports + `max_print_outputs_length=2000` | 13/77 (16.9%) | **4/32 (12.5%)** *(2/32 = **6.2%** excl. 2 transient SSL timeouts)* | **-63.0%** *(code/parse)* |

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
├── docs/                          # Screenshot checklist & 2m30s demo video script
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
- Public APIs & Inference: [Groq Cloud](https://groq.com) (open-weight inference), [PyPI JSON API](https://warehouse.pypa.io/api-reference/json.html), [npm Registry & Downloads API](https://github.com/npm/registry), [Open-Meteo Weather API](https://open-meteo.com/), and [Hacker News Firebase API](https://github.com/HackerNews/API).
- UI Polish Methodology: [`unslop`](https://github.com/heydamir/unslop) by Damir Sokolovsky (`@heydamir`, CC BY 4.0) used to refine the FastAPI Web Demo workbench UI.

Licensed under the [MIT License](LICENSE).
