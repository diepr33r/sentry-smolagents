# Video Demo Script (2 Minutes 30 Seconds)

- **Target length:** `2:30` (150 seconds) — tight, zero dead air, recorded at 1080p (1920×1080).
- **Pre-recording setup (1 minute before hitting Record):**
  1. Start the Web Demo UI: `.venv\Scripts\python.exe scripts\run_web_demo.py`
  2. Open **4 browser tabs** in order:
     - Tab 1: `http://127.0.0.1:8000` (Web Demo UI — pre-select Hero Task **`B01`** or **`A03`**, Model: `openai/gpt-oss-20b` or `openai/gpt-oss-120b` depending on live TPD availability, Mode: `V2 Optimized · Adaptive Router`)
     - Tab 2: Sentry AI Agents Overview (`https://quangdiep.sentry.io/insights/ai/agents/`)
     - Tab 3: Sentry Trace `fe91c62065484d65aa1d33607e5bee38` (3-level nested `CodeAgent` waterfall) & `8b598cbad1d343bf93e33b76d7795229` (V1 retry spiral)
     - Tab 4: Sentry Conversations (`v1.0-baseline-D02-code-52036799`) & Monitor (`https://quangdiep.sentry.io/monitors/11258536/`)

---

## Scene-by-Scene Breakdown

### `0:00 – 0:20` · The Hook & The Gap (20s)
- **On Screen:** Tab 2 (Sentry AI Agents Overview) → quick pan over the 3-level span architecture diagram in `README.md`.
- **Voiceover:**
  > "Hugging Face `smolagents` claims its `CodeAgent` cuts token usage by ~30% by writing Python instead of JSON tool calls. When I tried to test that claim with Sentry AI Agent Monitoring, I hit a gap: `sentry-sdk` had no official integration for `smolagents`. So I built `sentry-smolagents` — emitting full 3-level nested spans with zero duplicate `gen_ai.chat` calls — and benchmarked 3 open-weight Groq models across 5 live, zero-mock APIs."

### `0:20 – 0:55` · What Sentry Caught in `v1.0-baseline` (35s)
- **On Screen:** Tab 3 — show trace `fe91c62065484d65aa1d33607e5bee38` (expand `invoke_agent → python_interpreter → 5× get_pypi_package_info` in 1 step, `3,197` tokens), then switch to failing V1 traces `6c39a3d3deec4b0b9a486bf8b7eb3260` (`30,232` tokens retry spiral) and `50e20f7c05bc435fa48f595c2901f032` (`HTTP 413` payload bloat).
- **Voiceover:**
  > "Look at Sentry's nested trace waterfall on task B01: `CodeAgent` executes five live PyPI calls inside a single `python_interpreter` span — 1 step, 3,197 tokens, PASS. But overall in `v1.0-baseline`, 65% of runs crashed. Sentry didn't just show failures — it pinpointed five exact root causes: raw API JSON payloads blowing up HTTP 413 limits, Qwen hitting Groq's 1,000-output-token cap on Step 1, `tool_choice='required'` crashing `gpt-oss` on plain-text answers, hallucinated tool names, and 30,000-token parse retry spirals."

### `0:55 – 1:35` · Live Playground Demo: V2 Adaptive Run → Open Directly in Sentry (40s)
- **On Screen:** Tab 1 (`http://127.0.0.1:8000` — Live Playground). Click Hero Task **`B01`** (or **`A03`**), select **`V2 Optimized · Adaptive Router`**, click **▶ Run Agent** (or **⚡ Compare V1 vs V2 Side-by-Side**). Wait ~3–8s for result card with `EVAL PASS`, compact tokens, routing badge (`Adaptive → ...`), and click **Open in Sentry ↗** right next to the live Trace ID!
- **Voiceover:**
  > "To fix all five issues in `v2.0-optimized`, I added tool output projection — shrinking PyPI payloads by 97.3% — a provider-aware 800-token cap for Qwen, a tool-choice impedance guard with plain-text fallback, pre-authorized sandbox imports, and an `AdaptiveAgentRouter`. Let's run it live right here in our FastAPI playground. Notice the router picks the optimal architecture, tags `smolagents.routed_by=adaptive_v2`, passes deterministic evaluation, and gives us a one-click link straight into Sentry Trace Explorer — where every chat span, token count, and nested tool call appears live."

### `1:35 – 2:05` · Before vs After Impact & Benchmark Analytics (30s)
- **On Screen:** Switch to Tab 1 → **Benchmark Analytics** tab showing real `v1.0-baseline` vs `v2.0-optimized` tables loaded directly from `summary.csv`. Briefly show `A03` comparison (`20,476 → 2,994` tokens, `-85.4%`; `126.7s → 12.7s`, `-90.0%`).
- **Voiceover:**
  > "In our Benchmark Analytics tab — reading live JSONL and CSV checkpoints with zero hardcoded numbers — matched-pair pass rate jumped from 28.6% to 82.1% (+53.5 percentage points). On `gpt-oss-120b`, V2 cut average tokens by 24.8% and P50 latency by 38.5%. On `qwen3.8-27b`, pass rate surged from 10% to 90%. And on small `gpt-oss-20b`, our Adaptive Router rescued pass rate from 0% all the way to 100%. All HTTP 429 OTPM, HTTP 413 bloat, and HTTP 400 tool-choice crashes dropped to zero."

### `2:05 – 2:30` · Bonus Features & Wrap-Up (25s)
- **On Screen:** Tab 4 — show Sentry **Conversations** (`v1.0-baseline-D02-code-52036799`, 3 turns grouped cleanly) → switch to Sentry Monitor **`Smolagents AI Token & Retry Guard`** (`6K` warning / `10K` critical threshold cutting across V1 spikes).
- **Voiceover:**
  > "Finally, we wired up multi-turn `gen_ai.conversation.id` grouping so Sentry Conversations tracks 3-turn memory workflows end-to-end, plus a Spans Metric Monitor alerting whenever chat tokens spike past 6,000 or 10,000. Everything — `SmolagentsIntegration`, all 22 automated tests, real JSONL results, and this FastAPI demo — is open source under MIT. Thanks for watching!"
