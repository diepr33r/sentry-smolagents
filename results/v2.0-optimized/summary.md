# Benchmark Summary (v2.0-optimized)

- Source: `results\v2.0-optimized\runs.jsonl`
- Total unique turns: `56`

## Overall (Model x Agent Type)

| Model | Agent | Turns | Pass Rate | Error Runs | P50 (s) | P95 (s) | Total In/Out/Tot Tokens | Avg In/Out/Tot Tokens | Avg Steps | Tool Calls | Tool Err | Interp Err | Tool Err Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 14 | 12/14 (85.7%) | 0 | 17.274 | 57.783 | 88491/11013/99504 | 6320.8/786.6/7107.4 | 2.07 | 78 | 2 | 2 | 5.1% |
| openai/gpt-oss-120b | ToolCallingAgent | 14 | 6/14 (42.9%) | 8 | 43.008 | 73.93 | 134614/6275/140889 | 9615.3/448.2/10063.5 | 4.71 | 42 | 1 | 0 | 2.4% |
| openai/gpt-oss-20b | AdaptiveAgent | 4 | 4/4 (100.0%) | 0 | 32.251 | 70.302 | 38742/1371/40113 | 9685.5/342.8/10028.2 | 4.0 | 16 | 1 | 0 | 6.2% |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 2/4 (50.0%) | 2 | 41.011 | 103.491 | 30916/1182/32098 | 7729.0/295.5/8024.5 | 3.75 | 13 | 0 | 0 | 0.0% |
| qwen/qwen3.8-27b | CodeAgent | 10 | 9/10 (90.0%) | 0 | 40.12 | 61.206 | 65376/4308/69684 | 6537.6/430.8/6968.4 | 2.1 | 57 | 2 | 1 | 5.3% |
| qwen/qwen3.8-27b | ToolCallingAgent | 10 | 9/10 (90.0%) | 1 | 20.049 | 33.461 | 54887/1647/56534 | 5488.7/164.7/5653.4 | 2.0 | 32 | 0 | 0 | 0.0% |

## Breakdown by Category (Task Category x Model x Agent Type)

| Category | Model | Agent | Turns | Pass Rate | Error Runs | P50 (s) | P95 (s) | Avg Tokens | Avg Steps | Tool Err | Interp Err |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| messy_data_and_edge_cases | openai/gpt-oss-120b | CodeAgent | 2 | 1/2 (50.0%) | 0 | 6.883 | 10.406 | 3612.0 | 1.0 | 0 | 0 |
| messy_data_and_edge_cases | openai/gpt-oss-120b | ToolCallingAgent | 2 | 0/2 (0.0%) | 2 | 11.152 | 13.495 | 1353.0 | 1.5 | 0 | 0 |
| multi_item_aggregation | openai/gpt-oss-120b | CodeAgent | 6 | 6/6 (100.0%) | 0 | 43.626 | 70.074 | 10865.5 | 3.0 | 2 | 2 |
| multi_item_aggregation | openai/gpt-oss-120b | ToolCallingAgent | 6 | 4/6 (66.7%) | 2 | 42.355 | 59.977 | 13930.0 | 5.83 | 0 | 0 |
| multi_item_aggregation | openai/gpt-oss-20b | AdaptiveAgent | 2 | 2/2 (100.0%) | 0 | 58.398 | 73.703 | 15513.5 | 6.0 | 1 | 0 |
| multi_item_aggregation | openai/gpt-oss-20b | ToolCallingAgent | 2 | 1/2 (50.0%) | 1 | 93.755 | 106.273 | 12665.5 | 5.5 | 0 | 0 |
| multi_item_aggregation | qwen/qwen3.8-27b | CodeAgent | 4 | 4/4 (100.0%) | 0 | 48.852 | 53.134 | 7390.5 | 2.0 | 1 | 0 |
| multi_item_aggregation | qwen/qwen3.8-27b | ToolCallingAgent | 4 | 4/4 (100.0%) | 0 | 20.977 | 24.116 | 6240.8 | 2.0 | 0 | 0 |
| simple_lookup | openai/gpt-oss-120b | CodeAgent | 6 | 5/6 (83.3%) | 0 | 13.129 | 30.814 | 4514.5 | 1.5 | 0 | 0 |
| simple_lookup | openai/gpt-oss-120b | ToolCallingAgent | 6 | 2/6 (33.3%) | 4 | 45.729 | 84.245 | 9100.5 | 4.67 | 1 | 0 |
| simple_lookup | openai/gpt-oss-20b | AdaptiveAgent | 2 | 2/2 (100.0%) | 0 | 15.802 | 22.378 | 4543.0 | 2.0 | 0 | 0 |
| simple_lookup | openai/gpt-oss-20b | ToolCallingAgent | 2 | 1/2 (50.0%) | 1 | 2.068 | 2.164 | 3383.5 | 2.0 | 0 | 0 |
| simple_lookup | qwen/qwen3.8-27b | CodeAgent | 6 | 5/6 (83.3%) | 0 | 35.185 | 60.922 | 6687.0 | 2.17 | 1 | 1 |
| simple_lookup | qwen/qwen3.8-27b | ToolCallingAgent | 6 | 5/6 (83.3%) | 1 | 18.538 | 35.279 | 5261.8 | 2.0 | 0 | 0 |

## Failure & Error Breakdown

### Turn-Level Failure Causes

| Primary Failure Cause | Count |
|---|---:|
| HTTP 400 (Tool schema validation) | 10 |
| Wrong answer (eval failed) | 3 |
| HTTP 400 (Other) | 1 |

### Step-Level Retried / Captured Errors (inside smolagents loop)

| Step Error Type | Count |
|---|---:|
| AgentParsingError (code/tool parse) | 14 |
| AgentMaxStepsError (max steps) | 4 |
| InterpreterError (other runtime) | 3 |
| Tool runtime/validation error | 2 |

## Top 8 High-Token / Error Traces (for Sentry UI Inspection)

| Model | Agent | Task | Turn | Status / Pass | Tokens | Latency (s) | Tool/Interp Err | Trace ID | Conversation ID | Notes |
|---|---|---|---:|---|---:|---:|---:|---|---|---|
| openai/gpt-oss-120b | CodeAgent | B03 | 1 | ok/True | 22231 | 77.756 | 2/2 | `9ed35710e9df43fc84ae0e4cfed7478f` | `-` | ok (2 step errs) |
| openai/gpt-oss-20b | AdaptiveAgent | B02 | 1 | ok/True | 15504 | 41.392 | 1/0 | `02195aef734a437e84e7d95b699ae34c` | `-` | ok (1 step errs) |
| openai/gpt-oss-120b | ToolCallingAgent | B01 | 1 | ok/True | 16855 | 55.227 | 0/0 | `351c90acab9a4042aad4392a2d91bb63` | `-` | ok (2 step errs) |
| openai/gpt-oss-120b | ToolCallingAgent | B02 | 1 | ok/True | 16655 | 42.958 | 0/0 | `def9d1d73d75459296fca2cd1870c3b9` | `-` | ok (3 step errs) |
| openai/gpt-oss-120b | ToolCallingAgent | A01 | 1 | ok/True | 15813 | 45.751 | 0/0 | `0c562c11afe34edba7c743275c7a080d` | `-` | ok (4 step errs) |
| openai/gpt-oss-20b | AdaptiveAgent | B01 | 1 | ok/True | 15523 | 75.404 | 0/0 | `ba616823a4e64668aa1a2bfb4ee6cef4` | `-` | ok |
| openai/gpt-oss-120b | ToolCallingAgent | B03 | 1 | error/False | 12518 | 61.561 | 0/0 | `d979b53823ea4ff4a60070f10767a8f8` | `-` | HTTP 400 (Tool schema validation) |
| qwen/qwen3.8-27b | CodeAgent | A04 | 1 | ok/False | 9494 | 67.799 | 1/1 | `7ba489c20d2e41cb9a9ccc3f54d6f530` | `-` | Wrong answer (eval failed) (1 step errs) |
