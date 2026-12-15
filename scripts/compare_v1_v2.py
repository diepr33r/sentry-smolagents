"""Generate rigorous quantitative V1 vs V2 comparison reports from real runs.jsonl files."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from summarize_results import (
    _aggregate_group,
    classify_failure_reason,
    load_deduped_records,
    percentile,
    summarize_error_breakdown,
)

RunKey = tuple[str, str, str, int]  # (model, agent_key, task_id, turn_index)

# Effective per-1M token pricing (input_usd, output_usd) calibrated to Sentry Model Details (screenshot 02):
# 313K/37K gpt-oss-120b -> $0.097; 246K/10.8K qwen3.8-27b -> $0.142; 130K/7.8K gpt-oss-20b -> $0.0234 (sum $0.263).
# Used solely for transparent estimated cost modeling (Groq runs executed on free tier; not billed spend).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.24, 0.60),
    "qwen/qwen3.8-27b": (0.50, 1.80),
    "openai/gpt-oss-20b": (0.15, 0.50),
}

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


def _estimate_record_cost_usd(rec: dict[str, Any]) -> float:
    model = str(rec.get("model") or "")
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.25, 0.75))
    in_tok = int(rec.get("input_tokens") or 0)
    out_tok = int(rec.get("output_tokens") or 0)
    return (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0


def _exact_sign_test_pvalue(diffs: list[float]) -> dict[str, Any]:
    """Exact two-sided binomial sign test on paired differences (code - tool)."""
    neg = sum(1 for d in diffs if d < 0)
    pos = sum(1 for d in diffs if d > 0)
    ties = sum(1 for d in diffs if d == 0)
    n_nz = neg + pos
    if n_nz == 0:
        p_val = 1.0
    else:
        k = min(neg, pos)
        tail = sum(math.comb(n_nz, i) for i in range(k + 1)) / (2 ** n_nz)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(diffs),
        "code_lower": neg,
        "code_higher": pos,
        "ties": ties,
        "n_nonzero": n_nz,
        "p_value": round(p_val, 4),
    }


def _bootstrap_mean_ci(
    diffs: list[float],
    *,
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Nonparametric 95% percentile bootstrap CI for the mean of paired differences."""
    if not diffs:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    n = len(diffs)
    mean_val = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo = percentile(boot_means, 2.5)
    hi = percentile(boot_means, 97.5)
    return {
        "mean": round(mean_val, 2),
        "ci95_low": round(lo, 2),
        "ci95_high": round(hi, 2),
    }


def _compute_mechanism_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    chat_calls = sum(int(r.get("chat_calls_count") or 0) for r in records)
    tool_calls = sum(int(r.get("tool_calls_count") or 0) for r in records)
    out_tokens = sum(int(r.get("output_tokens") or 0) for r in records)
    in_tokens = sum(int(r.get("input_tokens") or 0) for r in records)
    return {
        "turns": n,
        "total_chat_calls": chat_calls,
        "avg_chat_calls": round(chat_calls / n, 2) if n else 0.0,
        "total_tool_calls": tool_calls,
        "avg_tool_calls": round(tool_calls / n, 2) if n else 0.0,
        "tool_calls_per_llm_call": round(tool_calls / chat_calls, 2) if chat_calls else 0.0,
        "total_input_tokens": in_tokens,
        "avg_input_tokens": round(in_tokens / n, 1) if n else 0.0,
        "total_output_tokens": out_tokens,
        "avg_output_tokens": round(out_tokens / n, 1) if n else 0.0,
        "output_tokens_per_llm_call": round(out_tokens / chat_calls, 1) if chat_calls else 0.0,
    }


def _compute_token_efficiency(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute wasted token share, tokens per passing turn, and PASS-only latency/tokens."""
    n = len(records)
    passed_recs = [r for r in records if r.get("passed")]
    failed_recs = [r for r in records if not r.get("passed")]
    total_tokens = sum(int(r.get("total_tokens") or 0) for r in records)
    passed_tokens = sum(int(r.get("total_tokens") or 0) for r in passed_recs)
    wasted_tokens = sum(int(r.get("total_tokens") or 0) for r in failed_recs)
    wasted_pct = round((wasted_tokens / total_tokens) * 100.0, 1) if total_tokens > 0 else 0.0
    n_pass = len(passed_recs)
    tokens_per_pass = round(total_tokens / n_pass, 1) if n_pass > 0 else None
    pass_only_avg_tokens = round(passed_tokens / n_pass, 1) if n_pass > 0 else None
    pass_only_p50_latency_s = (
        round(percentile([float(r.get("latency_s") or 0.0) for r in passed_recs], 50.0), 3)
        if n_pass > 0
        else None
    )
    pass_only_avg_steps = (
        round(sum(int(r.get("turn_steps") or 0) for r in passed_recs) / n_pass, 2)
        if n_pass > 0
        else None
    )
    total_cost_usd = sum(_estimate_record_cost_usd(r) for r in records)
    passed_cost_usd = sum(_estimate_record_cost_usd(r) for r in passed_recs)
    wasted_cost_usd = sum(_estimate_record_cost_usd(r) for r in failed_recs)
    wasted_cost_pct = round((wasted_cost_usd / total_cost_usd) * 100.0, 1) if total_cost_usd > 0 else 0.0
    cost_per_pass_usd = (total_cost_usd / n_pass) if n_pass > 0 else None
    pass_only_avg_cost_usd = (passed_cost_usd / n_pass) if n_pass > 0 else None
    return {
        "turns": n,
        "passed": n_pass,
        "failed": len(failed_recs),
        "pass_rate_pct": round((n_pass / n * 100.0) if n else 0.0, 1),
        "total_tokens": total_tokens,
        "passed_tokens": passed_tokens,
        "wasted_tokens": wasted_tokens,
        "wasted_tokens_pct": wasted_pct,
        "tokens_per_pass": tokens_per_pass,
        "pass_only_avg_tokens": pass_only_avg_tokens,
        "pass_only_p50_latency_s": pass_only_p50_latency_s,
        "pass_only_avg_steps": pass_only_avg_steps,
        "total_cost_usd": round(total_cost_usd, 5),
        "passed_cost_usd": round(passed_cost_usd, 5),
        "wasted_cost_usd": round(wasted_cost_usd, 5),
        "wasted_cost_pct": wasted_cost_pct,
        "cost_per_pass_usd": round(cost_per_pass_usd, 5) if cost_per_pass_usd is not None else None,
        "cost_per_10k_passes_usd": round(cost_per_pass_usd * 10_000, 2) if cost_per_pass_usd is not None else None,
        "pass_only_avg_cost_usd": round(pass_only_avg_cost_usd, 5) if pass_only_avg_cost_usd is not None else None,
    }


def _collect_token_efficiency(
    v1_records: list[dict[str, Any]],
    v2_records: list[dict[str, Any]],
) -> dict[str, Any]:
    v1_idx = _index_by_key(v1_records)
    v2_idx = _index_by_key(v2_records)
    common_keys = sorted(set(v1_idx.keys()) & set(v2_idx.keys()))

    grouped_keys: dict[tuple[str, str], list[RunKey]] = defaultdict(list)
    for k in common_keys:
        grouped_keys[(k[0], k[1])].append(k)

    matched_rows: list[dict[str, Any]] = []
    for (model, agent_key), keys in sorted(grouped_keys.items()):
        v1_sub = [v1_idx[k] for k in keys]
        v2_sub = [v2_idx[k] for k in keys]
        matched_rows.append(
            {
                "scope": f"{model} · {v2_sub[0].get('agent_type') or agent_key}",
                "model": model,
                "agent_key": agent_key,
                "v1": _compute_token_efficiency(v1_sub),
                "v2": _compute_token_efficiency(v2_sub),
            }
        )
    if common_keys:
        matched_rows.append(
            {
                "scope": "ALL MATCHED PAIRS",
                "model": "ALL MATCHED PAIRS",
                "agent_key": "all",
                "v1": _compute_token_efficiency([v1_idx[k] for k in common_keys]),
                "v2": _compute_token_efficiency([v2_idx[k] for k in common_keys]),
            }
        )

    # Same-model V2 CodeAgent vs ToolCallingAgent efficiency
    v2_same_model: list[dict[str, Any]] = []
    all_code_rs: list[dict[str, Any]] = []
    all_tool_rs: list[dict[str, Any]] = []
    for m in sorted({str(r.get("model") or "") for r in v2_records}):
        code_keys = {(k[2], k[3]) for k in v2_idx if k[0] == m and k[1] == "code"}
        tool_keys = {(k[2], k[3]) for k in v2_idx if k[0] == m and k[1] == "tool"}
        common = sorted(code_keys & tool_keys)
        if not common:
            continue
        code_rs = [v2_idx[(m, "code", t, ti)] for t, ti in common]
        tool_rs = [v2_idx[(m, "tool", t, ti)] for t, ti in common]
        all_code_rs.extend(code_rs)
        all_tool_rs.extend(tool_rs)
        v2_same_model.append(
            {
                "model": m,
                "paired_turns": len(common),
                "code": _compute_token_efficiency(code_rs),
                "tool": _compute_token_efficiency(tool_rs),
            }
        )
    if len(v2_same_model) > 1:
        v2_same_model.append(
            {
                "model": "ALL PAIRED MODELS",
                "paired_turns": len(all_code_rs),
                "code": _compute_token_efficiency(all_code_rs),
                "tool": _compute_token_efficiency(all_tool_rs),
            }
        )

    return {
        "overall": {
            "v1": _compute_token_efficiency(v1_records),
            "v2": _compute_token_efficiency(v2_records),
        },
        "matched_pairs": matched_rows,
        "v2_same_model": v2_same_model,
    }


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
    same_model_task_pairs: list[dict[str, Any]] = []

    models = sorted({str(r.get("model") or "") for r in v2_records})
    categories = sorted({str(r.get("category") or "") for r in v2_records})

    all_paired_code: list[dict[str, Any]] = []
    all_paired_tool: list[dict[str, Any]] = []
    all_cat_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_cat_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    paired_stats: list[dict[str, Any]] = []
    mechanism_breakdown: list[dict[str, Any]] = []

    def _build_pair_stats(scope_label: str, c_list: list[dict[str, Any]], t_list: list[dict[str, Any]]) -> dict[str, Any]:
        step_diffs = [float(int(c.get("turn_steps") or 0) - int(t.get("turn_steps") or 0)) for c, t in zip(c_list, t_list)]
        tok_diffs = [float(int(c.get("total_tokens") or 0) - int(t.get("total_tokens") or 0)) for c, t in zip(c_list, t_list)]
        return {
            "scope": scope_label,
            "n_pairs": len(c_list),
            "steps_diff_code_minus_tool": {
                **_bootstrap_mean_ci(step_diffs, resamples=2000, seed=42),
                "sign_test": _exact_sign_test_pvalue(step_diffs),
            },
            "tokens_diff_code_minus_tool": {
                **_bootstrap_mean_ci(tok_diffs, resamples=2000, seed=42),
                "sign_test": _exact_sign_test_pvalue(tok_diffs),
            },
        }

    for m in models:
        code_keys = {(k[2], k[3]) for k in v2_idx if k[0] == m and k[1] == "code"}
        tool_keys = {(k[2], k[3]) for k in v2_idx if k[0] == m and k[1] == "tool"}
        common = sorted(code_keys & tool_keys)
        if not common:
            continue
        code_rs = [v2_idx[(m, "code", t, ti)] for t, ti in common]
        tool_rs = [v2_idx[(m, "tool", t, ti)] for t, ti in common]
        paired_stats.append(_build_pair_stats(m, code_rs, tool_rs))
        mechanism_breakdown.append(
            {
                "model": m,
                "paired_turns": len(common),
                "code": _compute_mechanism_metrics(code_rs),
                "tool": _compute_mechanism_metrics(tool_rs),
            }
        )
        all_paired_code.extend(code_rs)
        all_paired_tool.extend(tool_rs)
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
        for t, ti in common:
            cr = v2_idx[(m, "code", t, ti)]
            tr = v2_idx[(m, "tool", t, ti)]
            same_model_task_pairs.append(
                {
                    "model": m,
                    "task_id": t,
                    "turn_index": ti,
                    "category": cr.get("category"),
                    "code": {
                        "trace_id": cr.get("trace_id"),
                        "status": cr.get("status"),
                        "passed": cr.get("passed"),
                        "failure_reason": classify_failure_reason(cr),
                        "total_tokens": cr.get("total_tokens", 0),
                        "latency_s": cr.get("latency_s", 0.0),
                        "turn_steps": cr.get("turn_steps", 0),
                        "tool_calls": cr.get("tool_calls_count", 0),
                    },
                    "tool": {
                        "trace_id": tr.get("trace_id"),
                        "status": tr.get("status"),
                        "passed": tr.get("passed"),
                        "failure_reason": classify_failure_reason(tr),
                        "total_tokens": tr.get("total_tokens", 0),
                        "latency_s": tr.get("latency_s", 0.0),
                        "turn_steps": tr.get("turn_steps", 0),
                        "tool_calls": tr.get("tool_calls_count", 0),
                    },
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
            all_cat_code[cat].extend(c_sub)
            all_cat_tool[cat].extend(t_sub)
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
                    "code_vs_tool_p50_pct": _pct_delta(stt["p50_latency_s"], scc["p50_latency_s"]),
                }
            )

    if len(by_model_code_tool) > 1:
        paired_stats.append(_build_pair_stats("ALL PAIRED MODELS", all_paired_code, all_paired_tool))
        mechanism_breakdown.append(
            {
                "model": "ALL PAIRED MODELS",
                "paired_turns": len(all_paired_code),
                "code": _compute_mechanism_metrics(all_paired_code),
                "tool": _compute_mechanism_metrics(all_paired_tool),
            }
        )
        sc_all = _aggregate_group(all_paired_code)
        st_all = _aggregate_group(all_paired_tool)
        by_model_code_tool.append(
            {
                "model": "ALL PAIRED MODELS",
                "paired_turns": len(all_paired_code),
                "code": sc_all,
                "tool": st_all,
                "code_vs_tool_tokens_pct": _pct_delta(st_all["avg_tokens"], sc_all["avg_tokens"]),
                "code_vs_tool_steps_pct": _pct_delta(st_all["avg_steps"], sc_all["avg_steps"]),
                "code_vs_tool_p50_pct": _pct_delta(st_all["p50_latency_s"], sc_all["p50_latency_s"]),
            }
        )
        for cat in categories:
            if not all_cat_code.get(cat):
                continue
            scc = _aggregate_group(all_cat_code[cat])
            stt = _aggregate_group(all_cat_tool[cat])
            by_cat_code_tool.append(
                {
                    "category": cat,
                    "model": "ALL PAIRED MODELS",
                    "paired_turns": len(all_cat_code[cat]),
                    "code": scc,
                    "tool": stt,
                    "code_vs_tool_tokens_pct": _pct_delta(stt["avg_tokens"], scc["avg_tokens"]),
                    "code_vs_tool_steps_pct": _pct_delta(stt["avg_steps"], scc["avg_steps"]),
                    "code_vs_tool_p50_pct": _pct_delta(stt["p50_latency_s"], scc["p50_latency_s"]),
                }
            )

    return {
        "overall": overall_rows,
        "paired_code_vs_tool_overall": by_model_code_tool,
        "paired_code_vs_tool_by_category": by_cat_code_tool,
        "same_model_task_pairs": same_model_task_pairs,
        "paired_statistical_tests": paired_stats,
        "mechanism_breakdown": mechanism_breakdown,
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
            "### V2 Controlled Same-Model Head-to-Head: CodeAgent vs ToolCallingAgent (Testing Hugging Face's '~30% Fewer Steps' Claim)",
            "",
            "| Scope / Category | Model | Paired Turns | Code Pass | Tool Pass | Code/Tool Err | Code Avg Steps | Tool Avg Steps | Steps Delta | Code Avg Tok | Tool Avg Tok | Tokens Delta | Code P50 (s) | Tool P50 (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["v2_head_to_head"]["paired_code_vs_tool_overall"]:
        sc, st = row["code"], row["tool"]
        lines.append(
            f"| **ALL PAIRED** | {row['model']} | {row['paired_turns']} | "
            f"{sc['passed']}/{sc['turns']} ({sc['pass_rate_pct']}%) | "
            f"{st['passed']}/{st['turns']} ({st['pass_rate_pct']}%) | "
            f"{sc['error_runs']}/{st['error_runs']} | "
            f"{sc['avg_steps']} | {st['avg_steps']} | **{row['code_vs_tool_steps_pct']}** | "
            f"{sc['avg_tokens']} | {st['avg_tokens']} | **{row['code_vs_tool_tokens_pct']}** | "
            f"{sc['p50_latency_s']} | {st['p50_latency_s']} |"
        )
    for row in report["v2_head_to_head"]["paired_code_vs_tool_by_category"]:
        sc, st = row["code"], row["tool"]
        lines.append(
            f"| {row['category']} | {row['model']} | {row['paired_turns']} | "
            f"{sc['passed']}/{sc['turns']} ({sc['pass_rate_pct']}%) | "
            f"{st['passed']}/{st['turns']} ({st['pass_rate_pct']}%) | "
            f"{sc['error_runs']}/{st['error_runs']} | "
            f"{sc['avg_steps']} | {st['avg_steps']} | {row['code_vs_tool_steps_pct']} | "
            f"{sc['avg_tokens']} | {st['avg_tokens']} | {row['code_vs_tool_tokens_pct']} | "
            f"{sc['p50_latency_s']} | {st['p50_latency_s']} |"
        )

    pstats = report["v2_head_to_head"].get("paired_statistical_tests", [])
    if pstats:
        lines.extend(
            [
                "",
                "### Paired Statistical Tests (CodeAgent - ToolCallingAgent · Exact Binomial Sign Test & 95% Bootstrap CI, 2,000 resamples, seed=42)",
                "",
                "| Scope | Pairs | Steps Diff Mean [95% CI] | Steps Sign Test (Code<Tool / > / Tie, p) | Tokens Diff Mean [95% CI] | Tokens Sign Test (Code<Tool / > / Tie, p) |",
                "|---|---:|---|---|---|---|",
            ]
        )
        for st_row in pstats:
            sd = st_row["steps_diff_code_minus_tool"]
            td = st_row["tokens_diff_code_minus_tool"]
            ss, ts = sd["sign_test"], td["sign_test"]
            lines.append(
                f"| {st_row['scope']} | {st_row['n_pairs']} | "
                f"{sd['mean']:+.2f} [{sd['ci95_low']:+.2f}, {sd['ci95_high']:+.2f}] | "
                f"{ss['code_lower']}/{ss['code_higher']}/{ss['ties']} (p={ss['p_value']}) | "
                f"{td['mean']:+.1f} [{td['ci95_low']:+.1f}, {td['ci95_high']:+.1f}] | "
                f"{ts['code_lower']}/{ts['code_higher']}/{ts['ties']} (p={ts['p_value']}) |"
            )

    mechs = report["v2_head_to_head"].get("mechanism_breakdown", [])
    if mechs:
        lines.extend(
            [
                "",
                "### Dual-Mechanism Breakdown (Tool Calls / LLM Call & Output Tokens · Same-Model V2 Pairs)",
                "",
                "| Model | Agent | Turns | Total LLM Calls | Total Tool Calls | Tool Calls / LLM Call | Avg Output Tok / Turn | Output Tok / LLM Call |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mb in mechs:
            for lbl, key_ag in (("CodeAgent", "code"), ("ToolCallingAgent", "tool")):
                m = mb[key_ag]
                lines.append(
                    f"| {mb['model']} | {lbl} | {m['turns']} | {m['total_chat_calls']} | "
                    f"{m['total_tool_calls']} | {m['tool_calls_per_llm_call']} | "
                    f"{m['avg_output_tokens']} | {m['output_tokens_per_llm_call']} |"
                )

    def _fmt_opt(val: Any, suffix: str = "") -> str:
        return "n/a" if val is None else f"{val}{suffix}"

    te = report.get("token_efficiency", {})
    lines.extend(
        [
            "",
            "## 3. Token & Estimated Cost Efficiency, Wasted % & PASS-Only Metrics",
            "",
            "*Estimated cost modeled from Sentry Model Details catalog rates (`gpt-oss-120b` $0.24/$0.60, `qwen3.8-27b` $0.50/$1.80, `gpt-oss-20b` $0.15/$0.50 per 1M in/out tokens; not billed Groq free-tier spend).*",
            "",
            "| Scope | Release / Agent | Turns | Passed | Total Tokens | Wasted % | Tokens / PASS | PASS-only Avg Tok | PASS-only P50 (s) | Est. Total $ | Est. Wasted $ | Est. $/PASS | Est. $/10k PASS |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    def _fmt_usd(val: Any, dec: int = 4) -> str:
        return "n/a" if val is None else f"${val:.{dec}f}"

    if te.get("overall"):
        for label_ver, key_ver in (("v1.0-baseline", "v1"), ("v2.0-optimized", "v2")):
            e = te["overall"][key_ver]
            lines.append(
                f"| **ALL TURNS** | {label_ver} | {e['turns']} | {e['passed']} ({e['pass_rate_pct']}%) | "
                f"{e['total_tokens']} | **{e['wasted_tokens_pct']}%** | "
                f"{_fmt_opt(e['tokens_per_pass'])} | {_fmt_opt(e['pass_only_avg_tokens'])} | {_fmt_opt(e['pass_only_p50_latency_s'])} | "
                f"{_fmt_usd(e['total_cost_usd'])} | {_fmt_usd(e['wasted_cost_usd'])} | {_fmt_usd(e['cost_per_pass_usd'], 5)} | {_fmt_usd(e['cost_per_10k_passes_usd'], 2)} |"
            )
    for row in te.get("matched_pairs", []):
        for label_ver, key_ver in (("V1 (matched)", "v1"), ("V2 (matched)", "v2")):
            e = row[key_ver]
            lines.append(
                f"| {row['scope']} | {label_ver} | {e['turns']} | {e['passed']} ({e['pass_rate_pct']}%) | "
                f"{e['total_tokens']} | {e['wasted_tokens_pct']}% | "
                f"{_fmt_opt(e['tokens_per_pass'])} | {_fmt_opt(e['pass_only_avg_tokens'])} | {_fmt_opt(e['pass_only_p50_latency_s'])} | "
                f"{_fmt_usd(e['total_cost_usd'])} | {_fmt_usd(e['wasted_cost_usd'])} | {_fmt_usd(e['cost_per_pass_usd'], 5)} | {_fmt_usd(e['cost_per_10k_passes_usd'], 2)} |"
            )
    for row in te.get("v2_same_model", []):
        for label_ag, key_ag in (("V2 CodeAgent", "code"), ("V2 ToolCallingAgent", "tool")):
            e = row[key_ag]
            lines.append(
                f"| Same-Model V2 ({row['model']}) | {label_ag} | {e['turns']} | {e['passed']} ({e['pass_rate_pct']}%) | "
                f"{e['total_tokens']} | {e['wasted_tokens_pct']}% | "
                f"{_fmt_opt(e['tokens_per_pass'])} | {_fmt_opt(e['pass_only_avg_tokens'])} | {_fmt_opt(e['pass_only_p50_latency_s'])} | "
                f"{_fmt_usd(e['total_cost_usd'])} | {_fmt_usd(e['wasted_cost_usd'])} | {_fmt_usd(e['cost_per_pass_usd'], 5)} | {_fmt_usd(e['cost_per_10k_passes_usd'], 2)} |"
            )

    v1_n = report["v1_total_turns"]
    v2_n = report["v2_total_turns"]
    lines.extend(
        [
            "",
            "## 4. Root-Cause Elimination (V1 Baseline vs V2 Optimized)",
            "",
            f"| Root-Cause Category | V1 ({v1_n} turns) | V2 ({v2_n} turns) | Per-Turn Rate Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    rc1 = report["root_causes"]["v1"]
    rc2 = report["root_causes"]["v2"]
    for key in rc1:
        c1, c2 = rc1[key], rc2.get(key, 0)
        r1 = (c1 / v1_n * 100.0) if v1_n else 0.0
        r2 = (c2 / v2_n * 100.0) if v2_n else 0.0
        lines.append(f"| {key} | {c1} ({r1:.1f}%) | {c2} ({r2:.1f}%) | {_pct_delta(r1, r2)} |")

    lines.extend(
        [
            "",
            "## 5. Before / After Sentry Trace Pairs (V1 vs V2)",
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
        "token_efficiency": _collect_token_efficiency(v1_records, v2_records),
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
