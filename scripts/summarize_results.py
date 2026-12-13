"""Aggregate benchmark runs.jsonl into rich Markdown and CSV summary tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (e.g. 50 or 95) over a list of numbers."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def load_deduped_records(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load JSONL records, keeping the latest record for each (model, agent_key, task_id, turn_index)."""
    latest: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            key = (
                str(rec.get("model") or ""),
                str(rec.get("agent_key") or rec.get("agent_type") or ""),
                str(rec.get("task_id") or ""),
                int(rec.get("turn_index") or 1),
            )
            latest[key] = rec
    return list(latest.values())


def _aggregate_group(group_records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(group_records)
    latencies = [float(r.get("latency_s") or 0.0) for r in group_records]
    in_tokens = [int(r.get("input_tokens") or 0) for r in group_records]
    out_tokens = [int(r.get("output_tokens") or 0) for r in group_records]
    tot_tokens = [int(r.get("total_tokens") or 0) for r in group_records]
    steps = [int(r.get("turn_steps") or 0) for r in group_records]
    tool_calls = sum(int(r.get("tool_calls_count") or 0) for r in group_records)
    tool_errors = sum(int(r.get("tool_error_count") or 0) for r in group_records)
    interp_errors = sum(int(r.get("interpreter_error_count") or 0) for r in group_records)
    passed_count = sum(1 for r in group_records if r.get("passed"))
    error_runs = sum(1 for r in group_records if r.get("status") != "ok")

    combined_tool_errors = tool_errors + interp_errors
    tool_error_rate = (combined_tool_errors / tool_calls * 100.0) if tool_calls > 0 else 0.0

    return {
        "turns": n,
        "passed": passed_count,
        "pass_rate_pct": round((passed_count / n * 100.0) if n else 0.0, 1),
        "error_runs": error_runs,
        "p50_latency_s": round(percentile(latencies, 50.0), 3),
        "p95_latency_s": round(percentile(latencies, 95.0), 3),
        "avg_latency_s": round(sum(latencies) / n if n else 0.0, 3),
        "total_input_tokens": sum(in_tokens),
        "avg_input_tokens": round(sum(in_tokens) / n if n else 0.0, 1),
        "total_output_tokens": sum(out_tokens),
        "avg_output_tokens": round(sum(out_tokens) / n if n else 0.0, 1),
        "total_tokens": sum(tot_tokens),
        "avg_tokens": round(sum(tot_tokens) / n if n else 0.0, 1),
        "avg_steps": round(sum(steps) / n if n else 0.0, 2),
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "interpreter_errors": interp_errors,
        "tool_error_rate_pct": round(tool_error_rate, 1),
    }


def classify_failure_reason(rec: dict[str, Any]) -> str:
    """Classify the primary failure cause of a non-passing turn."""
    if rec.get("passed"):
        return "passed"
    err_msg = (rec.get("error_message") or "").lower()
    err_type = rec.get("error_type") or ""
    if rec.get("status") != "ok":
        if "tokens per day (tpd)" in err_msg or "on tokens per day" in err_msg:
            return "HTTP 429 (TPD daily quota)"
        if "otpm" in err_msg or "output tokens per minute" in err_msg:
            return "HTTP 429 (OTPM 1000)"
        if "413" in err_msg or "request too large" in err_msg:
            if "itpm" in err_msg or "input tokens per minute" in err_msg:
                return "HTTP 413 (Request too large / ITPM)"
            return "HTTP 413 (Request too large / TPM)"
        if "429" in err_msg or "rate limit" in err_msg:
            return "HTTP 429 (TPM / Rate limit)"
        if "tool choice is none" in err_msg:
            return "HTTP 400 (Tool choice is none)"
        if "tool choice is required" in err_msg:
            return "HTTP 400 (Tool choice is required)"
        if "tool call validation failed" in err_msg:
            return "HTTP 400 (Tool schema validation)"
        if "error code: 400" in err_msg:
            return "HTTP 400 (Other)"
        return f"Run Error ({err_type or 'Unknown'})"
    if rec.get("hit_max_steps"):
        return "Max steps reached"
    return "Wrong answer (eval failed)"


def summarize_error_breakdown(records: list[dict[str, Any]]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Return (turn_failure_counts, step_error_counts) sorted descending."""
    turn_failures: Counter[str] = Counter()
    step_errors: Counter[str] = Counter()

    for rec in records:
        if not rec.get("passed"):
            turn_failures[classify_failure_reason(rec)] += 1

        for raw_err in rec.get("step_errors") or []:
            lowered = str(raw_err).lower()
            if "agentmaxstepserror" in lowered:
                step_errors["AgentMaxStepsError (max steps)"] += 1
            elif "agentparsingerror" in lowered:
                step_errors["AgentParsingError (code/tool parse)"] += 1
            elif "not allowed" in lowered and "import" in lowered:
                step_errors["InterpreterError (unauthorized import)"] += 1
            elif "is not defined" in lowered:
                step_errors["InterpreterError (undefined variable/import)"] += 1
            elif "keyerror" in lowered or "could not index" in lowered:
                step_errors["InterpreterError (KeyError/indexing)"] += 1
            elif "syntaxerror" in lowered or "code parsing failed" in lowered:
                step_errors["InterpreterError (SyntaxError)"] += 1
            elif "404" in lowered or "not found" in lowered:
                step_errors["Tool runtime error (HTTP 404)"] += 1
            elif "agenttoolexecutionerror" in lowered or "agenttoolcallerror" in lowered:
                step_errors["Tool runtime/validation error"] += 1
            elif "agentexecutionerror" in lowered or "interpretererror" in lowered:
                step_errors["InterpreterError (other runtime)"] += 1
            else:
                step_errors[str(raw_err).split(":", 1)[0].strip() or "Other step error"] += 1

    return turn_failures.most_common(), step_errors.most_common()


def select_top_diagnostic_traces(records: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    """Select top traces by token consumption and tool/interpreter/run errors for Sentry UI inspection."""
    def _rank_key(rec: dict[str, Any]) -> tuple[int, int, float]:
        err_weight = (
            (1 if rec.get("status") != "ok" else 0)
            + int(rec.get("tool_error_count") or 0)
            + int(rec.get("interpreter_error_count") or 0)
        )
        return (int(rec.get("total_tokens") or 0) + err_weight * 3000, err_weight, float(rec.get("latency_s") or 0.0))

    return sorted(records, key=_rank_key, reverse=True)[:limit]


def summarize_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (overall_rows, category_rows) aggregated by model x agent_type (x category)."""
    overall_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    category_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        model = str(rec.get("model") or "unknown")
        agent_type = str(rec.get("agent_type") or rec.get("agent_key") or "unknown")
        category = str(rec.get("category") or "unknown")
        overall_groups[(model, agent_type)].append(rec)
        category_groups[(category, model, agent_type)].append(rec)

    overall_rows: list[dict[str, Any]] = []
    for (model, agent_type), grp in sorted(overall_groups.items()):
        overall_rows.append(
            {
                "model": model,
                "agent_type": agent_type,
                "category": "ALL",
                **_aggregate_group(grp),
            }
        )

    category_rows: list[dict[str, Any]] = []
    for (category, model, agent_type), grp in sorted(category_groups.items()):
        category_rows.append(
            {
                "model": model,
                "agent_type": agent_type,
                "category": category,
                **_aggregate_group(grp),
            }
        )

    return overall_rows, category_rows


def render_markdown(
    *,
    source_path: Path,
    records: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
) -> str:
    release = str(records[0].get("benchmark_release") or "unknown") if records else "unknown"
    turn_failures, step_errors = summarize_error_breakdown(records)
    top_traces = select_top_diagnostic_traces(records, limit=8)

    lines: list[str] = [
        f"# Benchmark Summary ({release})",
        "",
        f"- Source: `{source_path}`",
        f"- Total unique turns: `{len(records)}`",
        "",
        "## Overall (Model x Agent Type)",
        "",
        "| Model | Agent | Turns | Pass Rate | Error Runs | P50 (s) | P95 (s) | Total In/Out/Tot Tokens | Avg In/Out/Tot Tokens | Avg Steps | Tool Calls | Tool Err | Interp Err | Tool Err Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in overall_rows:
        lines.append(
            f"| {row['model']} | {row['agent_type']} | {row['turns']} | "
            f"{row['passed']}/{row['turns']} ({row['pass_rate_pct']}%) | {row['error_runs']} | "
            f"{row['p50_latency_s']} | {row['p95_latency_s']} | "
            f"{row['total_input_tokens']}/{row['total_output_tokens']}/{row['total_tokens']} | "
            f"{row['avg_input_tokens']}/{row['avg_output_tokens']}/{row['avg_tokens']} | "
            f"{row['avg_steps']} | {row['tool_calls']} | "
            f"{row['tool_errors']} | {row['interpreter_errors']} | {row['tool_error_rate_pct']}% |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Category (Task Category x Model x Agent Type)",
            "",
            "| Category | Model | Agent | Turns | Pass Rate | Error Runs | P50 (s) | P95 (s) | Avg Tokens | Avg Steps | Tool Err | Interp Err |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for row in category_rows:
        lines.append(
            f"| {row['category']} | {row['model']} | {row['agent_type']} | {row['turns']} | "
            f"{row['passed']}/{row['turns']} ({row['pass_rate_pct']}%) | {row['error_runs']} | "
            f"{row['p50_latency_s']} | {row['p95_latency_s']} | {row['avg_tokens']} | "
            f"{row['avg_steps']} | {row['tool_errors']} | {row['interpreter_errors']} |"
        )

    lines.extend(
        [
            "",
            "## Failure & Error Breakdown",
            "",
            "### Turn-Level Failure Causes",
            "",
            "| Primary Failure Cause | Count |",
            "|---|---:|",
        ]
    )
    if turn_failures:
        for cause, cnt in turn_failures:
            lines.append(f"| {cause} | {cnt} |")
    else:
        lines.append("| (none) | 0 |")

    lines.extend(
        [
            "",
            "### Step-Level Retried / Captured Errors (inside smolagents loop)",
            "",
            "| Step Error Type | Count |",
            "|---|---:|",
        ]
    )
    if step_errors:
        for stype, cnt in step_errors:
            lines.append(f"| {stype} | {cnt} |")
    else:
        lines.append("| (none) | 0 |")

    lines.extend(
        [
            "",
            "## Top 8 High-Token / Error Traces (for Sentry UI Inspection)",
            "",
            "| Model | Agent | Task | Turn | Status / Pass | Tokens | Latency (s) | Tool/Interp Err | Trace ID | Conversation ID | Notes |",
            "|---|---|---|---:|---|---:|---:|---:|---|---|---|",
        ]
    )
    for rec in top_traces:
        note = classify_failure_reason(rec) if not rec.get("passed") else "ok"
        if rec.get("step_errors"):
            note += f" ({len(rec['step_errors'])} step errs)"
        lines.append(
            f"| {rec.get('model')} | {rec.get('agent_type')} | {rec.get('task_id')} | "
            f"{rec.get('turn_index')} | {rec.get('status')}/{rec.get('passed')} | "
            f"{rec.get('total_tokens')} | {rec.get('latency_s')} | "
            f"{rec.get('tool_error_count', 0)}/{rec.get('interpreter_error_count', 0)} | "
            f"`{rec.get('trace_id')}` | `{rec.get('conversation_id') or '-'}` | {note} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_summary_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model",
        "agent_type",
        "category",
        "turns",
        "passed",
        "pass_rate_pct",
        "error_runs",
        "p50_latency_s",
        "p95_latency_s",
        "avg_latency_s",
        "total_input_tokens",
        "avg_input_tokens",
        "total_output_tokens",
        "avg_output_tokens",
        "total_tokens",
        "avg_tokens",
        "avg_steps",
        "tool_calls",
        "tool_errors",
        "interpreter_errors",
        "tool_error_rate_pct",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize runs.jsonl into summary.md and summary.csv.")
    parser.add_argument("jsonl_path", help="Path to runs.jsonl file.")
    parser.add_argument("--output-dir", default=None, help="Directory to write summary.md and summary.csv.")
    args = parser.parse_args(argv)

    source_path = Path(args.jsonl_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {source_path}")

    out_dir = Path(args.output_dir) if args.output_dir else source_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_deduped_records(source_path)
    overall_rows, category_rows = summarize_records(records)
    md_text = render_markdown(
        source_path=source_path,
        records=records,
        overall_rows=overall_rows,
        category_rows=category_rows,
    )

    md_path = out_dir / "summary.md"
    csv_path = out_dir / "summary.csv"
    md_path.write_text(md_text, encoding="utf-8")
    write_summary_csv(csv_path, overall_rows + category_rows)

    print(md_text)
    print(f"Saved Markdown summary -> {md_path}")
    print(f"Saved CSV summary      -> {csv_path}")


if __name__ == "__main__":
    main()
