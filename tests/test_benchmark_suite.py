"""Unit tests for benchmark tools, 40-turn task definitions, deterministic evaluator, resume, and summarizer."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

# Allow importing scripts/ helpers cleanly in pytest
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_benchmark
import summarize_results
from sentry_smolagents.benchmark import (
    DATA_CSV_PATH,
    GroundTruthCache,
    build_benchmark_tools,
    evaluate_answer,
    get_benchmark_conversations,
    get_benchmark_tasks,
    get_total_turn_count,
    load_oss_audit_rows,
    read_oss_audit_csv,
)
from sentry_smolagents.benchmark.evaluator import extract_numbers, parse_messy_number


def test_benchmark_task_counts_total_40_turns() -> None:
    tasks = get_benchmark_tasks()
    convs = get_benchmark_conversations()

    by_cat: dict[str, int] = {}
    for t in tasks:
        by_cat[t.category] = by_cat.get(t.category, 0) + 1

    assert by_cat == {
        "simple_lookup": 8,
        "multi_item_aggregation": 10,
        "messy_data_and_edge_cases": 10,
    }
    assert len(convs) == 4
    assert all(len(c.turns) == 3 for c in convs)
    assert get_total_turn_count() == 40

    # Unique IDs check
    task_ids = [t.task_id for t in tasks] + [c.conversation_key for c in convs]
    assert len(task_ids) == len(set(task_ids))


def test_tools_schema_and_csv_filtering() -> None:
    tools = build_benchmark_tools(mode="v1")
    names = {t.name for t in tools}
    assert names == {
        "get_pypi_package_info",
        "get_npm_package_info",
        "get_weather_forecast",
        "get_hn_stories",
        "get_hn_item",
        "read_oss_audit_csv",
    }

    assert DATA_CSV_PATH.exists()
    all_rows = load_oss_audit_rows()
    assert len(all_rows) == 25

    obs_csv = read_oss_audit_csv("observability")
    lines = [ln for ln in obs_csv.strip().splitlines() if ln.strip()]
    assert len(lines) == 6  # header + 5 observability packages
    assert "sentry-sdk" in obs_csv
    assert "fastapi" not in obs_csv

    # Verify nullable filter_category=None returns all 25 rows (Groq schema compatibility)
    full_csv_none = read_oss_audit_csv(None)
    assert len([ln for ln in full_csv_none.strip().splitlines() if ln.strip()]) == 26
    assert read_oss_audit_csv.inputs["filter_category"].get("nullable") is True


def test_messy_number_parser_and_extractor() -> None:
    assert parse_messy_number("2150") == 2150.0
    assert parse_messy_number("1,820") == 1820.0
    assert parse_messy_number("12.5k") == 12500.0
    assert parse_messy_number("21.4K") == 21400.0
    assert parse_messy_number("N/A") is None
    assert parse_messy_number("") is None

    nums = extract_numbers("Found 24 valid rows totaling 625,790 stars (avg 26.1k) and diff -4.5 C.")
    assert 24.0 in nums
    assert 625790.0 in nums
    assert 26100.0 in nums
    assert -4.5 in nums


def test_evaluator_csv_tasks_and_messy_edge_cases() -> None:
    cache = GroundTruthCache()
    tasks_by_id = {t.task_id: t for t in get_benchmark_tasks()}

    # A08: sentry-sdk MIT 9.6
    r_a08 = evaluate_answer(tasks_by_id["A08"].eval_spec, "sentry-sdk uses MIT license with security_score 9.6", cache=cache)
    assert r_a08.passed

    # C01: valid count and exact star sum from CSV
    rows = load_oss_audit_rows()
    valid_stars = [int(round(v)) for v in (parse_messy_number(r["stars_raw"]) for r in rows) if v is not None]
    r_c01_ok = evaluate_answer(
        tasks_by_id["C01"].eval_spec,
        f"There are {len(valid_stars)} valid rows with total stars = {sum(valid_stars):,}.",
        cache=cache,
    )
    assert r_c01_ok.passed
    r_c01_bad = evaluate_answer(tasks_by_id["C01"].eval_spec, "There are 25 rows with 1000 stars.", cache=cache)
    assert not r_c01_bad.passed

    # C03: missing fields in web_framework + testing -> django, litestar, hypothesis, playwright (4)
    r_c03 = evaluate_answer(
        tasks_by_id["C03"].eval_spec,
        "4 packages have missing/N/A fields: django, litestar, hypothesis, and playwright.",
        cache=cache,
    )
    assert r_c03.passed

    # D04 turns 1-3 (offline CSV conversation)
    d04 = next(c for c in get_benchmark_conversations() if c.conversation_key == "D04")
    r_t1 = evaluate_answer(d04.turns[0].eval_spec, "undici has N/A security_score; remaining 4 average 9.20.", cache=cache)
    r_t2 = evaluate_answer(d04.turns[1].eval_spec, "requests has the highest stars at 52,800.", cache=cache)
    r_t3 = evaluate_answer(
        d04.turns[2].eval_spec,
        "Summary: undici is N/A, avg security_score is 9.20, top package is requests with 52800 stars.",
        cache=cache,
    )
    assert r_t1.passed and r_t2.passed and r_t3.passed


def test_evaluator_mocked_live_api_and_404_specs() -> None:
    class FakeCache(GroundTruthCache):
        def pypi(self, package: str) -> dict[str, Any]:
            db = {
                "sentry-sdk": {"info": {"version": "3.1.0", "requires_python": ">=3.7"}, "release_count": 210},
                "pytest": {"info": {"version": "9.2.0", "requires_python": ">=3.10"}, "release_count": 150},
                "smolagents": {"info": {"version": "1.26.0", "requires_python": ">=3.10"}, "release_count": 60},
            }
            return db[package]

        def npm(self, package: str) -> dict[str, Any]:
            db = {
                "zod": {"metadata": {"version": "3.24.0", "license": "MIT"}, "monthly_downloads": 50_000_000},
                "axios": {"metadata": {"version": "1.8.0", "license": "MIT"}, "monthly_downloads": 200_000_000},
                "lodash": {"metadata": {"version": "4.17.21", "license": "MIT"}, "monthly_downloads": 180_000_000},
            }
            return db[package]

    fake = FakeCache()
    tasks_by_id = {t.task_id: t for t in get_benchmark_tasks()}

    assert evaluate_answer(tasks_by_id["A01"].eval_spec, "sentry-sdk 3.1.0 requires >=3.7", cache=fake).passed
    assert evaluate_answer(
        tasks_by_id["C06"].eval_spec,
        "nonexistent-pkg-sentry-bench-404999 returned HTTP 404 (not found); pytest latest is 9.2.0.",
        cache=fake,
    ).passed
    assert not evaluate_answer(
        tasks_by_id["C06"].eval_spec,
        "pytest latest is 9.2.0.",
        cache=fake,
    ).passed

    d02 = next(c for c in get_benchmark_conversations() if c.conversation_key == "D02")
    assert evaluate_answer(
        d02.turns[1].eval_spec,
        "axios has more monthly downloads than zod with a ratio of 4.00x.",
        cache=fake,
    ).passed


def test_select_workload_limit_and_resume_checkpoint_and_summarizer(tmp_path: Path) -> None:
    tasks, convs = run_benchmark.select_workload(categories=None, limit=1)
    assert len(tasks) == 3  # 1 per category A, B, C
    assert {t.category for t in tasks} == {
        "simple_lookup",
        "multi_item_aggregation",
        "messy_data_and_edge_cases",
    }
    assert len(convs) == 1
    assert len(convs[0].turns) == 3

    jsonl = tmp_path / "runs.jsonl"
    rec1 = {
        "benchmark_release": "v0.2-test",
        "model": "openai/gpt-oss-20b",
        "agent_type": "CodeAgent",
        "agent_key": "code",
        "task_id": "A01",
        "category": "simple_lookup",
        "turn_index": 1,
        "status": "ok",
        "latency_s": 2.0,
        "input_tokens": 1000,
        "output_tokens": 200,
        "total_tokens": 1200,
        "turn_steps": 1,
        "tool_calls_count": 2,
        "tool_error_count": 0,
        "interpreter_error_count": 0,
        "passed": True,
    }
    rec2 = {
        **rec1,
        "task_id": "B01",
        "category": "multi_item_aggregation",
        "latency_s": 6.0,
        "total_tokens": 3000,
        "input_tokens": 2500,
        "output_tokens": 500,
        "turn_steps": 2,
        "tool_calls_count": 5,
        "interpreter_error_count": 1,
        "passed": False,
    }
    run_benchmark.append_run_record(jsonl, rec1)
    run_benchmark.append_run_record(jsonl, rec2)

    completed = run_benchmark.load_completed_keys(jsonl)
    assert ("openai/gpt-oss-20b", "code", "A01", 1) in completed
    assert ("openai/gpt-oss-20b", "code", "B01", 1) in completed
    assert ("openai/gpt-oss-20b", "tool", "A01", 1) not in completed

    records = summarize_results.load_deduped_records(jsonl)
    overall, by_cat = summarize_results.summarize_records(records)
    assert len(overall) == 1
    assert overall[0]["turns"] == 2
    assert overall[0]["pass_rate_pct"] == 50.0
    assert overall[0]["p50_latency_s"] == 4.0
    assert overall[0]["p95_latency_s"] == 5.8
    assert overall[0]["total_tokens"] == 4200
    assert overall[0]["interpreter_errors"] == 1
    assert len(by_cat) == 2

    md = summarize_results.render_markdown(
        source_path=jsonl, records=records, overall_rows=overall, category_rows=by_cat
    )
    assert "openai/gpt-oss-20b" in md
    assert "CodeAgent" in md
    csv_out = tmp_path / "summary.csv"
    summarize_results.write_summary_csv(csv_out, overall + by_cat)
    assert csv_out.exists()
    assert len(csv_out.read_text(encoding="utf-8").splitlines()) == 4  # header + 1 overall + 2 cat


def test_preset_core24_and_explicit_task_ids() -> None:
    tasks, convs = run_benchmark.select_workload(preset="core24")
    assert len(tasks) == 18
    assert len(convs) == 2
    assert len(tasks) + sum(len(c.turns) for c in convs) == 24
    assert [t.task_id for t in tasks] == [
        "A01", "A02", "A03", "A04", "A05", "A06",
        "B01", "B02", "B03", "B04", "B05", "B06",
        "C01", "C02", "C03", "C04", "C05", "C06",
    ]
    assert [c.conversation_key for c in convs] == ["D01", "D02"]

    t4, c4 = run_benchmark.select_workload(task_ids=["A01", "A02", "B01", "B02"])
    assert [t.task_id for t in t4] == ["A01", "A02", "B01", "B02"]
    assert c4 == []

    with pytest.raises(ValueError):
        run_benchmark.select_workload(task_ids=["Z99"])


def test_tpd_limit_fail_fast_detection() -> None:
    tpd_exc = RuntimeError(
        "Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000"
    )
    tpm_exc = RuntimeError(
        "Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000"
    )
    assert run_benchmark.is_tpd_limit_error(tpd_exc) is True
    assert run_benchmark._is_transient_error(tpd_exc) is False
    assert run_benchmark.is_tpd_limit_error(tpm_exc) is False
    assert run_benchmark._is_transient_error(tpm_exc) is True


