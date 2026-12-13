"""Generate rigorous quantitative V1 vs V2 comparison reports from real runs.jsonl files."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from summarize_results import (
    _aggregate_group,
    classify_failure_reason,
    load_deduped_records,
    summarize_error_breakdown,
)

RunKey = tuple[str, str, str, int]  # (model, agent_key, task_id, turn_index)

BEFORE_AFTER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "label": "B01 · 5 PyPI Compare (gpt-oss-120b CodeAgent)",
        "model": "openai/gpt-oss-120b",
        "v1_agent": "code",
        "v2_agent": "code",
        "task_id": "B01",
        "turn_index": 1,
    },
    {
        "label": "B01 · 5 PyPI Compare (qwen3.8-27b ToolCallingAgent)",
        "model": "qwen/qwen3.8-27b",
        "v1_agent": "tool",
        "v2_agent": "tool",
        "task_id": "B01",
        "turn_index": 1,
    },
    {
        "label": "B05 · 4 Cities Weather (qwen3.8-27b ToolCallingAgent)",
        "model": "qwen/qwen3.8-27b",
        "v1_agent": "tool",
        "v2_agent": "tool",
        "task_id": "B05",
        "turn_index": 1,
    },
    {
        "label": "C02 · Messy CSV Audit (gpt-oss-120b CodeAgent)",
        "model": "openai/gpt-oss-120b",
        "v1_agent": "code",
        "v2_agent": "code",
        "task_id": "C02",
        "turn_index": 1,
    },
    {
        "label": "A03 · npm Lookup (gpt-oss-120b CodeAgent vs Adaptive/Tool)",
        "model": "openai/gpt-oss-120b",
        "v1_agent": "code",
        "v2_agent": "code",
        "v2_alt_agent": "adaptive",
        "task_id": "A03",
        "turn_index": 1,
    },
    {
        "label": "D02 · 3-Turn Conversation (qwen3.8-27b CodeAgent)",
        "model": "qwen/qwen3.8-27b",
        "v1_agent": "code",
        "v2_agent": "code",
        "task_id": "D02",
        "multi_turn": True,
    },
    {
        "label": "B01 · Small-Model Rescue (gpt-oss-20b ToolCallingAgent / Adaptive)",
        "model": "openai/gpt-oss-20b",
        "v1_agent": "tool",
        "v2_agent": "tool",
        "v2_alt_agent": "adaptive",
        "task_id": "B01",
        "turn_index": 1,
    },
)


def _index_by_key(records: list[dict[str, Any]]) -> dict[RunKey, dict[str, Any]]:
    idx: dict[RunKey, dict[str, Any]] = {}
    for rec in records:
        key: RunKey = (
            str(rec.get("model") or ""),
            str(rec.get("agent_key") or ""),
            str(rec.get("task_id") or ""),
            int(rec.get("turn_index") or 1),
        )
        idx[key] = rec
    return idx


def _pct_delta(old_val: float, new_val: float) -> str:
    if old_val == 0:
        return "n/a" if new_val == 0 else "+inf"
    delta = ((new_val - old_val) / old_val) * 100.0
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f}%"


def _count_root_causes(records: list[dict[str, Any]]) -> dict[str, int]:
    turn_counts_list, step_counts_list = summarize_error_breakdown(records)
    turn_counts = dict(turn_counts_list)
    step_counts = dict(step_counts_list)

    otpm = turn_counts.get("HTTP 429 (OTPM 1000)", 0)
    http413 = (
        turn_counts.get("HTTP 413 (Request too large / ITPM)", 0)
        + turn_counts.get("HTTP 413 (Request too large / TPM)", 0)
    )
    http400_choice = (
        turn_counts.get("HTTP 400 (Tool choice is none)", 0)
        + turn_counts.get("HTTP 400 (Tool choice is required)", 0)
    )
    http400_schema = (
        turn_counts.get("HTTP 400 (Tool schema validation)", 0)
        + turn_counts.get("HTTP 400 (Other)", 0)
    )
    interp_parse = sum(
        count
        for name, count in step_counts.items()
        if name.startswith("InterpreterError") or name.startswith("AgentParsingError")
    )
    return {
        "HTTP 429 (OTPM 1000)": otpm,
        "HTTP 413 (ITPM + TPM payload bloat)": http413,
        "HTTP 400 (Tool choice none/required)": http400_choice,
        "HTTP 400 (Tool schema / JSON args)": http400_schema,
        "Step-level InterpreterError + AgentParsingError": interp_parse,
        "Wrong answer (eval failed)": turn_counts.get("Wrong answer (eval failed)", 0),
        "Max steps reached": turn_counts.get("Max steps reached", 0),
        "Total failed turns": sum(1 for r in records if not r.get("passed")),
        "Total error runs (status != ok)": sum(1 for r in records if r.get("status") != "ok"),
    }


def _collect_matched_pairs(
    v1_records: list[dict[str, Any]],
    v2_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    v1_idx = _index_by_key(v1_records)
    v2_idx = _index_by_key(v2_records)
    common_keys = sorted(set(v1_idx.keys()) & set(v2_idx.keys()))

    grouped_keys: dict[tuple[str, str], list[RunKey]] = defaultdict(list)
    for k in common_keys:
        grouped_keys[(k[0], k[1])].append(k)

    rows: list[dict[str, Any]] = []
    for (model, agent_key), keys in sorted(grouped_keys.items()):
        v1_sub = [v1_idx[k] for k in keys]
        v2_sub = [v2_idx[k] for k in keys]
        s1 = _aggregate_group(v1_sub)
        s2 = _aggregate_group(v2_sub)
        rows.append(
            {
                "model": model,
                "agent_key": agent_key,
                "agent_type": v2_sub[0].get("agent_type") or agent_key,
                "matched_turns": len(keys),
                "v1": s1,
                "v2": s2,
                "token_delta_pct": _pct_delta(s1["avg_tokens"], s2["avg_tokens"]),
                "p50_delta_pct": _pct_delta(s1["p50_latency_s"], s2["p50_latency_s"]),
                "pass_rate_delta_pp": round(s2["pass_rate_pct"] - s1["pass_rate_pct"], 1),
            }
        )

    if common_keys:
        v1_all = [v1_idx[k] for k in common_keys]
        v2_all = [v2_idx[k] for k in common_keys]
        s1 = _aggregate_group(v1_all)
        s2 = _aggregate_group(v2_all)
        rows.append(
            {
                "model": "ALL MATCHED PAIRS",
                "agent_key": "all",
                "agent_type": "Combined",
                "matched_turns": len(common_keys),
                "v1": s1,
                "v2": s2,
                "token_delta_pct": _pct_delta(s1["avg_tokens"], s2["avg_tokens"]),
                "p50_delta_pct": _pct_delta(s1["p50_latency_s"], s2["p50_latency_s"]),
                "pass_rate_delta_pp": round(s2["pass_rate_pct"] - s1["pass_rate_pct"], 1),
            }
        )
    return rows


def _collect_v2_head_to_head(v2_records: list[dict[str, Any]]) -> dict[str, Any]:
    overall_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    cat_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for rec in v2_records:
        m = str(rec.get("model") or "")
        ak = str(rec.get("agent_key") or "")
        cat = str(rec.get("category") or "")
        overall_groups[(m, ak)].append(rec)
        cat_groups[(cat, m, ak)].append(rec)

    overall_rows = []
    for (m, ak), grp in sorted(overall_groups.items()):
        agg = _aggregate_group(grp)
        overall_rows.append(
            {
                "model": m,
                "agent_key": ak,
                "agent_type": grp[0].get("agent_type") or ak,
                **agg,
            }
        )

    # Fair CodeAgent vs ToolCallingAgent paired comparison inside V2 (exact common turns per model & category)
    v2_idx = _index_by_key(v2_records)
    by_model_code_tool: list[dict[str, Any]] = []
    by_cat_code_tool: list[dict[str, Any]] = []

    models = sorted({str(r.get("model") or "") for r in v2_records})
    categories = sorted({str(r.get("category") or "") for r in v2_records})

    for m in models:
        code_keys = {(k[2], k[3]) for k in v2_idx if k[0] == m and k[1] == "code"}
        tool_keys = {(k[2], k[3]) for k in v2_idx if k[0] == m and k[1] == "tool"}
        common = sorted(code_keys & tool_keys)
        if not common:
            continue
        code_rs = [v2_idx[(m, "code", t, ti)] for t, ti in common]
        tool_rs = [v2_idx[(m, "tool", t, ti)] for t, ti in common]
        sc = _aggregate_group(code_rs)
        st = _aggregate_group(tool_rs)
        by_model_code_tool.append(
            {
                "model": m,
                "paired_turns": len(common),
                "code": sc,
                "tool": st,
                "code_vs_tool_tokens_pct": _pct_delta(st["avg_tokens"], sc["avg_tokens"]),
                "code_vs_tool_steps_pct": _pct_delta(st["avg_steps"], sc["avg_steps"]),
                "code_vs_tool_p50_pct": _pct_delta(st["p50_latency_s"], sc["p50_latency_s"]),
            }
        )
        for cat in categories:
            cat_common = [
                (t, ti) for t, ti in common if v2_idx[(m, "code", t, ti)].get("category") == cat
            ]
            if not cat_common:
                continue
            c_sub = [v2_idx[(m, "code", t, ti)] for t, ti in cat_common]
            t_sub = [v2_idx[(m, "tool", t, ti)] for t, ti in cat_common]
            scc = _aggregate_group(c_sub)
            stt = _aggregate_group(t_sub)
            by_cat_code_tool.append(
                {
                    "category": cat,
                    "model": m,
                    "paired_turns": len(cat_common),
                    "code": scc,
                    "tool": stt,
                    "code_vs_tool_tokens_pct": _pct_delta(stt["avg_tokens"], scc["avg_tokens"]),
                    "code_vs_tool_steps_pct": _pct_delta(stt["avg_steps"], scc["avg_steps"]),
                }
            )

    return {
        "overall": overall_rows,
        "paired_code_vs_tool_overall": by_model_code_tool,
        "paired_code_vs_tool_by_category": by_cat_code_tool,
    }


def _collect_before_after_traces(
    v1_records: list[dict[str, Any]],
    v2_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    v1_idx = _index_by_key(v1_records)
    v2_idx = _index_by_key(v2_records)
    pairs: list[dict[str, Any]] = []

    def _summarize_rec(rec: dict[str, Any] | None) -> dict[str, Any] | None:
        if rec is None:
            return None
        return {
            "agent_key": rec.get("agent_key"),
            "routed_agent_type": rec.get("routed_agent_type") or rec.get("agent_type"),
            "trace_id": rec.get("trace_id"),
            "conversation_id": rec.get("conversation_id"),
            "status": rec.get("status"),
            "passed": rec.get("passed"),
            "failure_reason": classify_failure_reason(rec),
            "total_tokens": rec.get("total_tokens", 0),
            "input_tokens": rec.get("input_tokens", 0),
            "output_tokens": rec.get("output_tokens", 0),
            "latency_s": rec.get("latency_s", 0.0),
            "turn_steps": rec.get("turn_steps", 0),
            "tool_calls": rec.get("tool_calls_count", 0),
            "tool_errors": rec.get("tool_error_count", 0),
            "interpreter_errors": rec.get("interpreter_error_count", 0),
        }

    for spec in BEFORE_AFTER_SPECS:
        model = spec["model"]
        task_id = spec["task_id"]
        if spec.get("multi_turn"):
            v1_turns = [_summarize_rec(v1_idx.get((model, spec["v1_agent"], task_id, ti))) for ti in (1, 2, 3)]
            v2_turns = [_summarize_rec(v2_idx.get((model, spec["v2_agent"], task_id, ti))) for ti in (1, 2, 3)]
            pairs.append(
                {
                    "label": spec["label"],
                    "model": model,
                    "task_id": task_id,
                    "multi_turn": True,
                    "v1_turns": [t for t in v1_turns if t is not None],
                    "v2_turns": [t for t in v2_turns if t is not None],
                }
            )
            continue

        ti = int(spec.get("turn_index", 1))
        v1_rec = v1_idx.get((model, spec["v1_agent"], task_id, ti))
        v2_rec = v2_idx.get((model, spec["v2_agent"], task_id, ti))
        v2_alt = (
            v2_idx.get((model, spec["v2_alt_agent"], task_id, ti))
            if spec.get("v2_alt_agent")
            else None
        )
        pairs.append(
            {
                "label": spec["label"],
                "model": model,
                "task_id": task_id,
                "multi_turn": False,
                "v1": _summarize_rec(v1_rec),
                "v2": _summarize_rec(v2_rec),
                "v2_alt": _summarize_rec(v2_alt),
            }
        )
    return pairs


def render_comparison_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Scientific Comparison: v1.0-baseline vs v2.0-optimized",
        "",
        f"- V1 clean turns: `{report['v1_total_turns']}` (`{report['v1_source']}`)",
        f"- V2 clean turns: `{report['v2_total_turns']}` (`{report['v2_source']}`)",
        f"- V2 zero-duplicate chat check: `{report['v2_chat_origins']}`",
        "",
        "## 1. Matched-Pair Comparison (Exact Same Model x Agent x Task x Turn)",
        "",
        "| Model | Agent | Matched Turns | V1 Pass | V2 Pass (Delta) | V1 Err -> V2 Err | V1 P50 -> V2 P50 | V1 Avg Tok -> V2 Avg Tok (% Change) | V1 -> V2 Tool/Interp Err |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["matched_pairs"]:
        s1, s2 = row["v1"], row["v2"]
        pp_sign = "+" if row["pass_rate_delta_pp"] > 0 else ""
        lines.append(
            f"| {row['model']} | {row['agent_type']} | {row['matched_turns']} | "
            f"{s1['passed']}/{s1['turns']} ({s1['pass_rate_pct']}%) | "
            f"{s2['passed']}/{s2['turns']} ({s2['pass_rate_pct']}%, {pp_sign}{row['pass_rate_delta_pp']}pp) | "
            f"{s1['error_runs']} -> {s2['error_runs']} | "
            f"{s1['p50_latency_s']}s -> {s2['p50_latency_s']}s ({row['p50_delta_pct']}) | "
            f"{s1['avg_tokens']} -> {s2['avg_tokens']} ({row['token_delta_pct']}) | "
            f"{s1['tool_errors']}/{s1['interpreter_errors']} -> {s2['tool_errors']}/{s2['interpreter_errors']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Full V2 Head-to-Head (CodeAgent vs ToolCallingAgent vs AdaptiveAgent)",
            "",
            "| Model | Agent | Turns | Pass Rate | Err Runs | P50 (s) | P95 (s) | Avg In/Out/Tot Tokens | Avg Steps | Tool Calls | Tool/Interp Err |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["v2_head_to_head"]["overall"]:
        lines.append(
            f"| {row['model']} | {row['agent_type']} | {row['turns']} | "
            f"{row['passed']}/{row['turns']} ({row['pass_rate_pct']}%) | {row['error_runs']} | "
            f"{row['p50_latency_s']} | {row['p95_latency_s']} | "
            f"{row['avg_input_tokens']}/{row['avg_output_tokens']}/{row['avg_tokens']} | "
            f"{row['avg_steps']} | {row['tool_calls']} | {row['tool_errors']}/{row['interpreter_errors']} |"
        )

    lines.extend(
        [
            "",
            "### V2 Paired CodeAgent vs ToolCallingAgent (Testing Hugging Face's '~30% fewer tokens' Claim)",
            "",
            "| Scope / Category | Model | Paired Turns | Code Pass | Tool Pass | Code Avg Tok | Tool Avg Tok | Code vs Tool Tokens | Code Avg Steps | Tool Avg Steps |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["v2_head_to_head"]["paired_code_vs_tool_overall"]:
        sc, st = row["code"], row["tool"]
        lines.append(
            f"| **ALL PAIRED** | {row['model']} | {row['paired_turns']} | "
            f"{sc['passed']}/{sc['turns']} ({sc['pass_rate_pct']}%) | "
            f"{st['passed']}/{st['turns']} ({st['pass_rate_pct']}%) | "
            f"{sc['avg_tokens']} | {st['avg_tokens']} | **{row['code_vs_tool_tokens_pct']}** | "
            f"{sc['avg_steps']} | {st['avg_steps']} |"
        )
    for row in report["v2_head_to_head"]["paired_code_vs_tool_by_category"]:
        sc, st = row["code"], row["tool"]
        lines.append(
            f"| {row['category']} | {row['model']} | {row['paired_turns']} | "
            f"{sc['passed']}/{sc['turns']} ({sc['pass_rate_pct']}%) | "
            f"{st['passed']}/{st['turns']} ({st['pass_rate_pct']}%) | "
            f"{sc['avg_tokens']} | {st['avg_tokens']} | {row['code_vs_tool_tokens_pct']} | "
            f"{sc['avg_steps']} | {st['avg_steps']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Root-Cause Elimination (V1 Baseline vs V2 Optimized)",
            "",
            "| Root-Cause Category | V1 Count (77 turns) | V2 Count | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    rc1 = report["root_causes"]["v1"]
    rc2 = report["root_causes"]["v2"]
    for key in rc1:
        c1, c2 = rc1[key], rc2.get(key, 0)
        lines.append(f"| {key} | {c1} | {c2} | {_pct_delta(float(c1), float(c2))} |")

    lines.extend(
        [
            "",
            "## 4. Before / After Sentry Trace Pairs (V1 vs V2)",
            "",
        ]
    )
    for pair in report["before_after_traces"]:
        lines.append(f"### {pair['label']}")
        if pair["multi_turn"]:
            for label_ver, turns_list in (("V1", pair["v1_turns"]), ("V2", pair["v2_turns"])):
                if not turns_list:
                    lines.append(f"- **{label_ver}:** (not available)")
                    continue
                conv_id = turns_list[0].get("conversation_id")
                tot_tok = sum(t["total_tokens"] for t in turns_list)
                passed_n = sum(1 for t in turns_list if t["passed"])
                trace_str = ", ".join(f"T{i+1}=`{t['trace_id']}` ({t['total_tokens']} tok, {t['latency_s']}s, pass={t['passed']})" for i, t in enumerate(turns_list))
                lines.append(
                    f"- **{label_ver}** (`conversation_id={conv_id}`): {passed_n}/{len(turns_list)} PASS, total `{tot_tok}` tok — {trace_str}"
                )
        else:
            v1 = pair["v1"]
            v2 = pair["v2"]
            v2_alt = pair.get("v2_alt")
            if v1:
                lines.append(
                    f"- **V1 (`{v1['agent_key']}`):** trace=`{v1['trace_id']}` | status=`{v1['status']}` pass=`{v1['passed']}` ({v1['failure_reason']}) | `{v1['total_tokens']}` tok | `{v1['latency_s']}s` | steps=`{v1['turn_steps']}`"
                )
            else:
                lines.append("- **V1:** (not available)")
            if v2:
                lines.append(
                    f"- **V2 (`{v2['agent_key']}`):** trace=`{v2['trace_id']}` | status=`{v2['status']}` pass=`{v2['passed']}` ({v2['failure_reason']}) | `{v2['total_tokens']}` tok | `{v2['latency_s']}s` | steps=`{v2['turn_steps']}`"
                )
            else:
                lines.append("- **V2:** (not available)")
            if v2_alt:
                lines.append(
                    f"- **V2 Alt (`{v2_alt['agent_key']}` -> `{v2_alt['routed_agent_type']}`):** trace=`{v2_alt['trace_id']}` | status=`{v2_alt['status']}` pass=`{v2_alt['passed']}` ({v2_alt['failure_reason']}) | `{v2_alt['total_tokens']}` tok | `{v2_alt['latency_s']}s` | steps=`{v2_alt['turn_steps']}`"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def compare_v1_v2(
    v1_jsonl: Path,
    v2_jsonl: Path,
    *,
    md_out: Path,
    json_out: Path,
) -> dict[str, Any]:
    v1_records = load_deduped_records(v1_jsonl)
    v2_records = load_deduped_records(v2_jsonl)

    v2_chat_origins = sorted(
        {
            origin
            for r in v2_records
            for origin in (r.get("chat_origins") or [])
        }
    )

    report: dict[str, Any] = {
        "v1_source": str(v1_jsonl),
        "v2_source": str(v2_jsonl),
        "v1_total_turns": len(v1_records),
        "v2_total_turns": len(v2_records),
        "v2_chat_origins": v2_chat_origins,
        "matched_pairs": _collect_matched_pairs(v1_records, v2_records),
        "v2_head_to_head": _collect_v2_head_to_head(v2_records),
        "root_causes": {
            "v1": _count_root_causes(v1_records),
            "v2": _count_root_causes(v2_records),
        },
        "before_after_traces": _collect_before_after_traces(v1_records, v2_records),
    }

    md_text = render_comparison_markdown(report)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md_text, encoding="utf-8")
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare v1.0-baseline vs v2.0-optimized benchmark JSONL files.")
    parser.add_argument("--v1", default="results/v1.0-baseline/runs.jsonl")
    parser.add_argument("--v2", default="results/v2.0-optimized/runs.jsonl")
    parser.add_argument("--md-out", default="results/v1_vs_v2_comparison.md")
    parser.add_argument("--json-out", default="results/v1_vs_v2_comparison.json")
    args = parser.parse_args(argv)

    report = compare_v1_v2(
        Path(args.v1),
        Path(args.v2),
        md_out=Path(args.md_out),
        json_out=Path(args.json_out),
    )
    print(render_comparison_markdown(report))
    print(f"Saved Markdown -> {args.md_out}")
    print(f"Saved JSON     -> {args.json_out}")


if __name__ == "__main__":
    main()
