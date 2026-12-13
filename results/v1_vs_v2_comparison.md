# Scientific Comparison: v1.0-baseline vs v2.0-optimized

- V1 clean turns: `77` (`results\v1.0-baseline\runs.jsonl`)
- V2 clean turns: `32` (`results\v2.0-optimized\runs.jsonl`)
- V2 zero-duplicate chat check: `['auto.ai.smolagents']`

## 1. Matched-Pair Comparison (Exact Same Model x Agent x Task x Turn)

| Model | Agent | Matched Turns | V1 Pass | V2 Pass (Delta) | V1 Err -> V2 Err | V1 P50 -> V2 P50 | V1 Avg Tok -> V2 Avg Tok (% Change) | V1 -> V2 Tool/Interp Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 14 | 7/14 (50.0%) | 12/14 (85.7%, +35.7pp) | 3 -> 0 | 28.11s -> 17.274s (-38.5%) | 9447.4 -> 7107.4 (-24.8%) | 0/3 -> 2/2 |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 0/4 (0.0%) | 2/4 (50.0%, +50.0pp) | 4 -> 2 | 42.513s -> 41.011s (-3.5%) | 6654.0 -> 8024.5 (+20.6%) | 0/0 -> 0/0 |
| qwen/qwen3.8-27b | CodeAgent | 10 | 1/10 (10.0%) | 9/10 (90.0%, +80.0pp) | 9 -> 0 | 1.765s -> 40.12s (+2173.1%) | 1905.7 -> 6968.4 (+265.7%) | 0/0 -> 2/1 |
| ALL MATCHED PAIRS | Combined | 28 | 8/28 (28.6%) | 23/28 (82.1%, +53.5pp) | 16 -> 2 | 13.048s -> 30.523s (+133.9%) | 6354.9 -> 7188.8 (+13.1%) | 0/3 -> 4/3 |

## 2. Full V2 Head-to-Head (CodeAgent vs ToolCallingAgent vs AdaptiveAgent)

| Model | Agent | Turns | Pass Rate | Err Runs | P50 (s) | P95 (s) | Avg In/Out/Tot Tokens | Avg Steps | Tool Calls | Tool/Interp Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 14 | 12/14 (85.7%) | 0 | 17.274 | 57.783 | 6320.8/786.6/7107.4 | 2.07 | 78 | 2/2 |
| openai/gpt-oss-20b | AdaptiveAgent | 4 | 4/4 (100.0%) | 0 | 32.251 | 70.302 | 9685.5/342.8/10028.2 | 4.0 | 16 | 1/0 |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 2/4 (50.0%) | 2 | 41.011 | 103.491 | 7729.0/295.5/8024.5 | 3.75 | 13 | 0/0 |
| qwen/qwen3.8-27b | CodeAgent | 10 | 9/10 (90.0%) | 0 | 40.12 | 61.206 | 6537.6/430.8/6968.4 | 2.1 | 57 | 2/1 |

### V2 Paired CodeAgent vs ToolCallingAgent (Testing Hugging Face's '~30% fewer tokens' Claim)

| Scope / Category | Model | Paired Turns | Code Pass | Tool Pass | Code Avg Tok | Tool Avg Tok | Code vs Tool Tokens | Code Avg Steps | Tool Avg Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|

## 3. Root-Cause Elimination (V1 Baseline vs V2 Optimized)

| Root-Cause Category | V1 Count (77 turns) | V2 Count | Delta |
|---|---:|---:|---:|
| HTTP 429 (OTPM 1000) | 13 | 0 | -100.0% |
| HTTP 413 (ITPM + TPM payload bloat) | 17 | 0 | -100.0% |
| HTTP 400 (Tool choice none/required) | 14 | 0 | -100.0% |
| HTTP 400 (Tool schema / JSON args) | 6 | 2 | -66.7% |
| Step-level InterpreterError + AgentParsingError | 13 | 4 | -69.2% |
| Wrong answer (eval failed) | 9 | 3 | -66.7% |
| Max steps reached | 1 | 0 | -100.0% |
| Total failed turns | 60 | 5 | -91.7% |
| Total error runs (status != ok) | 50 | 2 | -96.0% |

## 4. Before / After Sentry Trace Pairs (V1 vs V2)

### B01 · 5 PyPI Compare (gpt-oss-120b CodeAgent)
- **V1 (`code`):** trace=`fe91c62065484d65aa1d33607e5bee38` | status=`ok` pass=`True` (passed) | `3197` tok | `15.422s` | steps=`1`
- **V2 (`code`):** trace=`b5004990341d43658bf335c0fc986c00` | status=`ok` pass=`True` (passed) | `10546` tok | `47.028s` | steps=`3`

### B01 · 5 PyPI Compare (qwen3.8-27b ToolCallingAgent)
- **V1 (`tool`):** trace=`0db950470c724e3e90d804357fdf8af0` | status=`error` pass=`False` (HTTP 413 (Request too large / ITPM)) | `2813` tok | `15.03s` | steps=`2`
- **V2:** (not available)

### B05 · 4 Cities Weather (qwen3.8-27b ToolCallingAgent)
- **V1 (`tool`):** trace=`8171fda3449b4a4f8717bc41f2533885` | status=`error` pass=`False` (HTTP 400 (Tool schema validation)) | `2775` tok | `49.237s` | steps=`2`
- **V2:** (not available)

### C02 · Messy CSV Audit (gpt-oss-120b CodeAgent)
- **V1 (`code`):** trace=`6c39a3d3deec4b0b9a486bf8b7eb3260` | status=`ok` pass=`False` (Wrong answer (eval failed)) | `30232` tok | `97.752s` | steps=`6`
- **V2 (`code`):** trace=`e73594682c73438a99350f5a8a17c99c` | status=`ok` pass=`False` (Wrong answer (eval failed)) | `3746` tok | `2.968s` | steps=`1`

### A03 · npm Lookup (gpt-oss-120b CodeAgent vs Adaptive/Tool)
- **V1 (`code`):** trace=`8b598cbad1d343bf93e33b76d7795229` | status=`ok` pass=`False` (Max steps reached) | `20476` tok | `126.72s` | steps=`7`
- **V2 (`code`):** trace=`46e819679b5a4a8e87ec9283166d768d` | status=`ok` pass=`True` (passed) | `2994` tok | `12.678s` | steps=`1`

### D02 · 3-Turn Conversation (qwen3.8-27b CodeAgent)
- **V1** (`conversation_id=v1.0-baseline-D02-code-52036799`): 3/3 PASS, total `34889` tok — T1=`cb93df9fc7a84e75be15349e2705b983` (10914 tok, 65.48s, pass=True), T2=`d17386a816b547a385309725d472f7f6` (11282 tok, 84.924s, pass=True), T3=`50abcff3706346e58f1721133fe9ba09` (12693 tok, 71.082s, pass=True)
- **V2:** (not available)

### B01 · Small-Model Rescue (gpt-oss-20b ToolCallingAgent / Adaptive)
- **V1 (`tool`):** trace=`50e20f7c05bc435fa48f595c2901f032` | status=`error` pass=`False` (HTTP 413 (Request too large / TPM)) | `16071` tok | `111.016s` | steps=`4`
- **V2 (`tool`):** trace=`e0502e90b0b5478f88b42d5a774e278f` | status=`error` pass=`False` (HTTP 400 (Other)) | `12485` tok | `107.664s` | steps=`6`
- **V2 Alt (`adaptive` -> `ToolCallingAgent`):** trace=`ba616823a4e64668aa1a2bfb4ee6cef4` | status=`ok` pass=`True` (passed) | `15523` tok | `75.404s` | steps=`6`
