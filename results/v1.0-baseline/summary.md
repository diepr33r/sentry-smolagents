# Benchmark Summary (v1.0-baseline)

- Source: `results\v1.0-baseline\runs.jsonl`
- Total unique turns: `77`

## Overall (Model x Agent Type)

| Model | Agent | Turns | Pass Rate | Error Runs | P50 (s) | P95 (s) | Total In/Out/Tot Tokens | Avg In/Out/Tot Tokens | Avg Steps | Tool Calls | Tool Err | Interp Err | Tool Err Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-120b | CodeAgent | 24 | 8/24 (33.3%) | 9 | 21.618 | 97.537 | 182455/21858/204313 | 7602.3/910.8/8513.0 | 2.58 | 103 | 1 | 5 | 5.8% |
| openai/gpt-oss-120b | ToolCallingAgent | 6 | 0/6 (0.0%) | 6 | 26.371 | 47.217 | 12370/525/12895 | 2061.7/87.5/2149.2 | 2.0 | 6 | 0 | 0 | 0.0% |
| openai/gpt-oss-20b | CodeAgent | 4 | 0/4 (0.0%) | 4 | 4.1 | 8.399 | 0/0/0 | 0.0/0.0/0.0 | 1.0 | 0 | 0 | 0 | 0.0% |
| openai/gpt-oss-20b | ToolCallingAgent | 4 | 0/4 (0.0%) | 4 | 42.513 | 101.955 | 25850/766/26616 | 6462.5/191.5/6654.0 | 2.75 | 7 | 0 | 0 | 0.0% |
| qwen/qwen3.8-27b | CodeAgent | 24 | 7/24 (29.2%) | 17 | 6.345 | 84.876 | 97475/4044/101519 | 4061.5/168.5/4230.0 | 1.79 | 60 | 1 | 1 | 3.3% |
| qwen/qwen3.8-27b | ToolCallingAgent | 15 | 2/15 (13.3%) | 10 | 49.237 | 165.338 | 69945/1843/71788 | 4663.0/122.9/4785.9 | 2.07 | 36 | 1 | 0 | 2.8% |

## Breakdown by Category (Task Category x Model x Agent Type)

| Category | Model | Agent | Turns | Pass Rate | Error Runs | P50 (s) | P95 (s) | Avg Tokens | Avg Steps | Tool Err | Interp Err |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| messy_data_and_edge_cases | openai/gpt-oss-120b | CodeAgent | 6 | 1/6 (16.7%) | 1 | 20.793 | 78.884 | 10504.2 | 2.83 | 1 | 0 |
| messy_data_and_edge_cases | qwen/qwen3.8-27b | CodeAgent | 6 | 3/6 (50.0%) | 3 | 40.118 | 89.721 | 6946.7 | 2.33 | 1 | 0 |
| messy_data_and_edge_cases | qwen/qwen3.8-27b | ToolCallingAgent | 3 | 0/3 (0.0%) | 1 | 90.045 | 315.924 | 7183.7 | 2.33 | 0 | 0 |
| multi_item_aggregation | openai/gpt-oss-120b | CodeAgent | 6 | 4/6 (66.7%) | 1 | 10.612 | 52.864 | 5249.8 | 1.67 | 0 | 1 |
| multi_item_aggregation | openai/gpt-oss-20b | CodeAgent | 2 | 0/2 (0.0%) | 2 | 4.851 | 8.27 | 0.0 | 1.0 | 0 | 0 |
| multi_item_aggregation | openai/gpt-oss-20b | ToolCallingAgent | 2 | 0/2 (0.0%) | 2 | 65.761 | 106.491 | 11124.0 | 3.5 | 0 | 0 |
| multi_item_aggregation | qwen/qwen3.8-27b | CodeAgent | 6 | 0/6 (0.0%) | 6 | 5.174 | 16.74 | 1483.7 | 1.5 | 0 | 0 |
| multi_item_aggregation | qwen/qwen3.8-27b | ToolCallingAgent | 6 | 0/6 (0.0%) | 6 | 15.148 | 41.197 | 2363.2 | 1.83 | 0 | 0 |
| multi_turn_conversation | openai/gpt-oss-120b | CodeAgent | 6 | 1/6 (16.7%) | 5 | 16.758 | 95.797 | 8835.0 | 2.83 | 0 | 2 |
| multi_turn_conversation | qwen/qwen3.8-27b | CodeAgent | 6 | 3/6 (50.0%) | 3 | 40.674 | 81.464 | 6280.5 | 1.83 | 0 | 1 |
| simple_lookup | openai/gpt-oss-120b | CodeAgent | 6 | 2/6 (33.3%) | 2 | 36.507 | 108.272 | 9463.2 | 3.0 | 0 | 2 |
| simple_lookup | openai/gpt-oss-120b | ToolCallingAgent | 6 | 0/6 (0.0%) | 6 | 26.371 | 47.217 | 2149.2 | 2.0 | 0 | 0 |
| simple_lookup | openai/gpt-oss-20b | CodeAgent | 2 | 0/2 (0.0%) | 2 | 4.1 | 6.689 | 0.0 | 1.0 | 0 | 0 |
| simple_lookup | openai/gpt-oss-20b | ToolCallingAgent | 2 | 0/2 (0.0%) | 2 | 42.513 | 49.798 | 2184.0 | 2.0 | 0 | 0 |
| simple_lookup | qwen/qwen3.8-27b | CodeAgent | 6 | 1/6 (16.7%) | 5 | 0.956 | 8.517 | 2209.0 | 1.5 | 0 | 0 |
| simple_lookup | qwen/qwen3.8-27b | ToolCallingAgent | 6 | 2/6 (33.3%) | 3 | 54.749 | 80.88 | 6009.7 | 2.17 | 1 | 0 |

## Failure & Error Breakdown

### Turn-Level Failure Causes

| Primary Failure Cause | Count |
|---|---:|
| HTTP 429 (OTPM 1000) | 13 |
| Wrong answer (eval failed) | 9 |
| HTTP 413 (Request too large / ITPM) | 9 |
| HTTP 413 (Request too large / TPM) | 8 |
| HTTP 400 (Tool choice is none) | 7 |
| HTTP 400 (Tool choice is required) | 7 |
| HTTP 400 (Tool schema validation) | 5 |
| Max steps reached | 1 |
| HTTP 400 (Other) | 1 |

### Step-Level Retried / Captured Errors (inside smolagents loop)

| Step Error Type | Count |
|---|---:|
| AgentParsingError (code/tool parse) | 7 |
| InterpreterError (other runtime) | 4 |
| AgentMaxStepsError (max steps) | 2 |
| InterpreterError (KeyError/indexing) | 1 |
| InterpreterError (undefined variable/import) | 1 |
| Tool runtime/validation error | 1 |

## Top 8 High-Token / Error Traces (for Sentry UI Inspection)

| Model | Agent | Task | Turn | Status / Pass | Tokens | Latency (s) | Tool/Interp Err | Trace ID | Conversation ID | Notes |
|---|---|---|---:|---|---:|---:|---:|---|---|---|
| openai/gpt-oss-120b | CodeAgent | C02 | 1 | ok/False | 30232 | 97.752 | 0/0 | `6c39a3d3deec4b0b9a486bf8b7eb3260` | `-` | Wrong answer (eval failed) (1 step errs) |
| openai/gpt-oss-120b | CodeAgent | D02 | 1 | ok/True | 27477 | 94.23 | 0/0 | `598545c3bac247f38fd545791c5f557b` | `v1.0-baseline-D02-code-35bfe4b7` | ok (2 step errs) |
| openai/gpt-oss-120b | CodeAgent | A03 | 1 | ok/False | 20476 | 126.72 | 0/0 | `8b598cbad1d343bf93e33b76d7795229` | `-` | Max steps reached (2 step errs) |
| openai/gpt-oss-20b | ToolCallingAgent | B01 | 1 | error/False | 16071 | 111.016 | 0/0 | `50e20f7c05bc435fa48f595c2901f032` | `-` | HTTP 413 (Request too large / TPM) |
| openai/gpt-oss-120b | CodeAgent | A02 | 1 | ok/True | 13791 | 37.612 | 0/1 | `10bd2ae3748e4fc3ae6dfc4214030fb7` | `-` | ok (1 step errs) |
| openai/gpt-oss-120b | CodeAgent | D01 | 1 | error/False | 12696 | 96.319 | 0/0 | `1ad4e1bdd3e94514b80408f3fe3a5810` | `v1.0-baseline-D01-code-c357d4aa` | HTTP 413 (Request too large / TPM) (1 step errs) |
| qwen/qwen3.8-27b | CodeAgent | C03 | 1 | ok/True | 14913 | 84.606 | 0/0 | `264cfb3c0153497a877ff4e3c5efb38f` | `-` | ok |
| openai/gpt-oss-120b | CodeAgent | B03 | 1 | ok/True | 11784 | 62.755 | 0/1 | `db2d47d4f03f4400929233451d5e6b77` | `-` | ok (1 step errs) |
