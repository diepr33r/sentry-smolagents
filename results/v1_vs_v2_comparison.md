# Scientific Comparison: v1.0-baseline vs v2.0-optimized

- V1 clean turns: `77` (`results\v1.0-baseline\runs.jsonl`)
- V2 clean turns: `56` (`results\v2.0-optimized\runs.jsonl`)
- V2 zero-duplicate chat check: `['auto.ai.smolagents']`

## 1. Matched-Pair Comparison (Exact Same Model x Agent x Task x Turn)

| Model | Agent | Matched Turns | V1 Pass | V2 Pass (Delta) | V1 Err -> V2 Err | V1 P50 -> V2 P50 | V1 Avg Tok -> V2 Avg Tok (% Change) | V1 -> V2 Tool/Interp Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 14 | 7/14 (50.0%) | 12/14 (85.7%, +35.7pp) | 3 -> 0 | 28.11s -> 17.274s (-38.5%) | 9447.4 -> 7107.4 (-24.8%) | 0/3 -> 2/2 |
| openai/gpt-oss-120b | ToolCallingAgent | 6 | 0/6 (0.0%) | 2/6 (33.3%, +33.3pp) | 6 -> 4 | 26.371s -> 45.729s (+73.4%) | 2149.2 -> 9100.5 (+323.4%) | 0/0 -> 1/0 |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 0/4 (0.0%) | 2/4 (50.0%, +50.0pp) | 4 -> 2 | 42.513s -> 41.011s (-3.5%) | 6654.0 -> 8024.5 (+20.6%) | 0/0 -> 0/0 |
| qwen/qwen3.8-27b | CodeAgent | 10 | 1/10 (10.0%) | 9/10 (90.0%, +80.0pp) | 9 -> 0 | 1.765s -> 40.12s (+2173.1%) | 1905.7 -> 6968.4 (+265.7%) | 0/0 -> 2/1 |
| qwen/qwen3.8-27b | ToolCallingAgent | 10 | 2/10 (20.0%) | 9/10 (90.0%, +70.0pp) | 7 -> 1 | 40.575s -> 20.049s (-50.6%) | 4445.8 -> 5653.4 (+27.2%) | 1/0 -> 0/0 |
| ALL MATCHED PAIRS | Combined | 44 | 10/44 (22.7%) | 34/44 (77.3%, +54.6pp) | 29 -> 7 | 22.138s -> 27.837s (+25.7%) | 5347.5 -> 7100.5 (+32.8%) | 1/3 -> 5/3 |

## 2. Full V2 Head-to-Head (CodeAgent vs ToolCallingAgent vs AdaptiveAgent)

| Model | Agent | Turns | Pass Rate | Err Runs | P50 (s) | P95 (s) | Avg In/Out/Tot Tokens | Avg Steps | Tool Calls | Tool/Interp Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 14 | 12/14 (85.7%) | 0 | 17.274 | 57.783 | 6320.8/786.6/7107.4 | 2.07 | 78 | 2/2 |
| openai/gpt-oss-120b | ToolCallingAgent | 14 | 6/14 (42.9%) | 8 | 43.008 | 73.93 | 9615.3/448.2/10063.5 | 4.71 | 42 | 1/0 |
| openai/gpt-oss-20b | AdaptiveAgent | 4 | 4/4 (100.0%) | 0 | 32.251 | 70.302 | 9685.5/342.8/10028.2 | 4.0 | 16 | 1/0 |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 2/4 (50.0%) | 2 | 41.011 | 103.491 | 7729.0/295.5/8024.5 | 3.75 | 13 | 0/0 |
| qwen/qwen3.8-27b | CodeAgent | 10 | 9/10 (90.0%) | 0 | 40.12 | 61.206 | 6537.6/430.8/6968.4 | 2.1 | 57 | 2/1 |
| qwen/qwen3.8-27b | ToolCallingAgent | 10 | 9/10 (90.0%) | 1 | 20.049 | 33.461 | 5488.7/164.7/5653.4 | 2.0 | 32 | 0/0 |

### V2 Controlled Same-Model Head-to-Head: CodeAgent vs ToolCallingAgent (Testing Hugging Face's '~30% Fewer Steps' Claim)

| Scope / Category | Model | Paired Turns | Code Pass | Tool Pass | Code/Tool Err | Code Avg Steps | Tool Avg Steps | Steps Delta | Code Avg Tok | Tool Avg Tok | Tokens Delta | Code P50 (s) | Tool P50 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL PAIRED** | openai/gpt-oss-120b | 14 | 12/14 (85.7%) | 6/14 (42.9%) | 0/8 | 2.07 | 4.71 | **-56.1%** | 7107.4 | 10063.5 | **-29.4%** | 17.274 | 43.008 |
| **ALL PAIRED** | qwen/qwen3.8-27b | 10 | 9/10 (90.0%) | 9/10 (90.0%) | 0/1 | 2.1 | 2.0 | **+5.0%** | 6968.4 | 5653.4 | **+23.3%** | 40.12 | 20.049 |
| **ALL PAIRED** | ALL PAIRED MODELS | 24 | 21/24 (87.5%) | 15/24 (62.5%) | 0/9 | 2.08 | 3.58 | **-41.9%** | 7049.5 | 8226.0 | **-14.3%** | 30.523 | 26.191 |
| messy_data_and_edge_cases | openai/gpt-oss-120b | 2 | 1/2 (50.0%) | 0/2 (0.0%) | 0/2 | 1.0 | 1.5 | -33.3% | 3612.0 | 1353.0 | +167.0% | 6.883 | 11.152 |
| multi_item_aggregation | openai/gpt-oss-120b | 6 | 6/6 (100.0%) | 4/6 (66.7%) | 0/2 | 3.0 | 5.83 | -48.5% | 10865.5 | 13930.0 | -22.0% | 43.626 | 42.355 |
| simple_lookup | openai/gpt-oss-120b | 6 | 5/6 (83.3%) | 2/6 (33.3%) | 0/4 | 1.5 | 4.67 | -67.9% | 4514.5 | 9100.5 | -50.4% | 13.129 | 45.729 |
| multi_item_aggregation | qwen/qwen3.8-27b | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 0/0 | 2.0 | 2.0 | 0.0% | 7390.5 | 6240.8 | +18.4% | 48.852 | 20.977 |
| simple_lookup | qwen/qwen3.8-27b | 6 | 5/6 (83.3%) | 5/6 (83.3%) | 0/1 | 2.17 | 2.0 | +8.5% | 6687.0 | 5261.8 | +27.1% | 35.185 | 18.538 |
| messy_data_and_edge_cases | ALL PAIRED MODELS | 2 | 1/2 (50.0%) | 0/2 (0.0%) | 0/2 | 1.0 | 1.5 | -33.3% | 3612.0 | 1353.0 | +167.0% | 6.883 | 11.152 |
| multi_item_aggregation | ALL PAIRED MODELS | 10 | 10/10 (100.0%) | 8/10 (80.0%) | 0/2 | 2.6 | 4.3 | -39.5% | 9475.5 | 10854.3 | -12.7% | 45.369 | 25.882 |
| simple_lookup | ALL PAIRED MODELS | 12 | 10/12 (83.3%) | 7/12 (58.3%) | 0/5 | 1.83 | 3.33 | -45.0% | 5600.8 | 7181.2 | -22.0% | 24.09 | 33.007 |

### Paired Statistical Tests (CodeAgent - ToolCallingAgent · Exact Binomial Sign Test & 95% Bootstrap CI, 2,000 resamples, seed=42)

| Scope | Pairs | Steps Diff Mean [95% CI] | Steps Sign Test (Code<Tool / > / Tie, p) | Tokens Diff Mean [95% CI] | Tokens Sign Test (Code<Tool / > / Tie, p) |
|---|---:|---|---|---|---|
| openai/gpt-oss-120b | 14 | -2.64 [-3.64, -1.71] | 11/0/3 (p=0.001) | -2956.1 [-6183.5, +193.6] | 9/5/0 (p=0.424) |
| qwen/qwen3.8-27b | 10 | +0.10 [-0.20, +0.40] | 1/2/7 (p=1.0) | +1315.0 [+2.0, +2745.2] | 1/9/0 (p=0.0215) |
| ALL PAIRED MODELS | 24 | -1.50 [-2.25, -0.75] | 12/2/10 (p=0.0129) | -1176.5 [-3349.9, +840.8] | 10/14/0 (p=0.5413) |

### Dual-Mechanism Breakdown (Tool Calls / LLM Call & Output Tokens · Same-Model V2 Pairs)

| Model | Agent | Turns | Total LLM Calls | Total Tool Calls | Tool Calls / LLM Call | Avg Output Tok / Turn | Output Tok / LLM Call |
|---|---|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 14 | 29 | 78 | 2.69 | 786.6 | 379.8 |
| openai/gpt-oss-120b | ToolCallingAgent | 14 | 66 | 42 | 0.64 | 448.2 | 95.1 |
| qwen/qwen3.8-27b | CodeAgent | 10 | 21 | 57 | 2.71 | 430.8 | 205.1 |
| qwen/qwen3.8-27b | ToolCallingAgent | 10 | 20 | 32 | 1.6 | 164.7 | 82.3 |
| ALL PAIRED MODELS | CodeAgent | 24 | 50 | 135 | 2.7 | 638.4 | 306.4 |
| ALL PAIRED MODELS | ToolCallingAgent | 24 | 86 | 74 | 0.86 | 330.1 | 92.1 |

## 3. Token & Estimated Cost Efficiency, Wasted % & PASS-Only Metrics

*Estimated cost modeled from Sentry Model Details catalog rates (`gpt-oss-120b` $0.24/$0.60, `qwen3.8-27b` $0.50/$1.80, `gpt-oss-20b` $0.15/$0.50 per 1M in/out tokens; not billed Groq free-tier spend).*

| Scope | Release / Agent | Turns | Passed | Total Tokens | Wasted % | Tokens / PASS | PASS-only Avg Tok | PASS-only P50 (s) | Est. Total $ | Est. Wasted $ | Est. $/PASS | Est. $/10k PASS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL TURNS** | v1.0-baseline | 77 | 17 (22.1%) | 417131 | **55.3%** | 24537.1 | 10968.5 | 52.926 | $0.1588 | $0.0807 | $0.00934 | $93.39 |
| **ALL TURNS** | v2.0-optimized | 56 | 42 (75.0%) | 438822 | **19.0%** | 10448.1 | 8465.8 | 29.441 | $0.1465 | $0.0230 | $0.00349 | $34.88 |
| openai/gpt-oss-120b · CodeAgent | V1 (matched) | 14 | 7 (50.0%) | 132264 | 55.0% | 18894.9 | 8495.4 | 22.28 | $0.0373 | $0.0207 | $0.00533 | $53.30 |
| openai/gpt-oss-120b · CodeAgent | V2 (matched) | 14 | 12 (85.7%) | 99504 | 9.8% | 8292.0 | 7477.3 | 20.289 | $0.0278 | $0.0029 | $0.00232 | $23.20 |
| openai/gpt-oss-120b · ToolCallingAgent | V1 (matched) | 6 | 0 (0.0%) | 12895 | 100.0% | n/a | n/a | n/a | $0.0033 | $0.0033 | n/a | n/a |
| openai/gpt-oss-120b · ToolCallingAgent | V2 (matched) | 6 | 2 (33.3%) | 54603 | 42.7% | 27301.5 | 15651.5 | 68.221 | $0.0139 | $0.0059 | $0.00696 | $69.56 |
| openai/gpt-oss-20b · ToolCallingAgent | V1 (matched) | 4 | 0 (0.0%) | 26616 | 100.0% | n/a | n/a | n/a | $0.0043 | $0.0043 | n/a | n/a |
| openai/gpt-oss-20b · ToolCallingAgent | V2 (matched) | 4 | 2 (50.0%) | 32098 | 45.8% | 16049.0 | 8695.0 | 41.011 | $0.0052 | $0.0024 | $0.00261 | $26.14 |
| qwen/qwen3.8-27b · CodeAgent | V1 (matched) | 10 | 1 (10.0%) | 19057 | 60.0% | 19057.0 | 7614.0 | 10.674 | $0.0103 | $0.0062 | $0.01030 | $103.01 |
| qwen/qwen3.8-27b · CodeAgent | V2 (matched) | 10 | 9 (90.0%) | 69684 | 13.6% | 7742.7 | 6687.8 | 39.951 | $0.0404 | $0.0051 | $0.00449 | $44.94 |
| qwen/qwen3.8-27b · ToolCallingAgent | V1 (matched) | 10 | 2 (20.0%) | 44458 | 52.7% | 22229.0 | 10504.0 | 58.975 | $0.0233 | $0.0126 | $0.01166 | $116.59 |
| qwen/qwen3.8-27b · ToolCallingAgent | V2 (matched) | 10 | 9 (90.0%) | 56534 | 0.0% | 6281.6 | 6281.6 | 20.108 | $0.0304 | $0.0000 | $0.00338 | $33.79 |
| ALL MATCHED PAIRS | V1 (matched) | 44 | 10 (22.7%) | 235290 | 62.6% | 23529.0 | 8809.0 | 26.127 | $0.0785 | $0.0470 | $0.00785 | $78.47 |
| ALL MATCHED PAIRS | V2 (matched) | 44 | 34 (77.3%) | 312423 | 18.3% | 9188.9 | 7504.3 | 27.837 | $0.1178 | $0.0163 | $0.00347 | $34.66 |
| Same-Model V2 (openai/gpt-oss-120b) | V2 CodeAgent | 14 | 12 (85.7%) | 99504 | 9.8% | 8292.0 | 7477.3 | 20.289 | $0.0278 | $0.0029 | $0.00232 | $23.20 |
| Same-Model V2 (openai/gpt-oss-120b) | V2 ToolCallingAgent | 14 | 6 (42.9%) | 140889 | 35.0% | 23481.5 | 15268.3 | 44.355 | $0.0361 | $0.0126 | $0.00601 | $60.12 |
| Same-Model V2 (qwen/qwen3.8-27b) | V2 CodeAgent | 10 | 9 (90.0%) | 69684 | 13.6% | 7742.7 | 6687.8 | 39.951 | $0.0404 | $0.0051 | $0.00449 | $44.94 |
| Same-Model V2 (qwen/qwen3.8-27b) | V2 ToolCallingAgent | 10 | 9 (90.0%) | 56534 | 0.0% | 6281.6 | 6281.6 | 20.108 | $0.0304 | $0.0000 | $0.00338 | $33.79 |
| Same-Model V2 (ALL PAIRED MODELS) | V2 CodeAgent | 24 | 21 (87.5%) | 169188 | 11.4% | 8056.6 | 7139.0 | 30.628 | $0.0683 | $0.0080 | $0.00325 | $32.52 |
| Same-Model V2 (ALL PAIRED MODELS) | V2 ToolCallingAgent | 24 | 15 (62.5%) | 197423 | 25.0% | 13161.5 | 9876.3 | 27.269 | $0.0665 | $0.0126 | $0.00443 | $44.32 |

## 4. Root-Cause Elimination (V1 Baseline vs V2 Optimized)

| Root-Cause Category | V1 (77 turns) | V2 (56 turns) | Per-Turn Rate Delta |
|---|---:|---:|---:|
| HTTP 429 (OTPM 1000) | 13 (16.9%) | 0 (0.0%) | -100.0% |
| HTTP 413 (ITPM + TPM payload bloat) | 17 (22.1%) | 0 (0.0%) | -100.0% |
| HTTP 400 (Tool choice none/required) | 14 (18.2%) | 0 (0.0%) | -100.0% |
| HTTP 400 (Tool schema / JSON args) | 6 (7.8%) | 11 (19.6%) | +152.1% |
| Step-level InterpreterError + AgentParsingError | 13 (16.9%) | 17 (30.4%) | +79.8% |
| Wrong answer (eval failed) | 9 (11.7%) | 3 (5.4%) | -54.2% |
| Max steps reached | 1 (1.3%) | 0 (0.0%) | -100.0% |
| Total failed turns | 60 (77.9%) | 14 (25.0%) | -67.9% |
| Total error runs (status != ok) | 50 (64.9%) | 11 (19.6%) | -69.8% |

## 5. Before / After Sentry Trace Pairs (V1 vs V2)

### B01 · 5 PyPI Compare (gpt-oss-120b CodeAgent)
- **V1 (`code`):** trace=`fe91c62065484d65aa1d33607e5bee38` | status=`ok` pass=`True` (passed) | `3197` tok | `15.422s` | steps=`1`
- **V2 (`code`):** trace=`b5004990341d43658bf335c0fc986c00` | status=`ok` pass=`True` (passed) | `10546` tok | `47.028s` | steps=`3`

### B01 · 5 PyPI Compare (qwen3.8-27b ToolCallingAgent)
- **V1 (`tool`):** trace=`0db950470c724e3e90d804357fdf8af0` | status=`error` pass=`False` (HTTP 413 (Request too large / ITPM)) | `2813` tok | `15.03s` | steps=`2`
- **V2 (`tool`):** trace=`c17eba5eda4f4084bf4c9f2659d13364` | status=`ok` pass=`True` (passed) | `6296` tok | `24.495s` | steps=`2`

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
