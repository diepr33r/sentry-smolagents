"""CLI benchmark runner pushing smolagents traces to Sentry with pacing, 429 backoff, and JSONL checkpoint/resume."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import sentry_sdk
from dotenv import load_dotenv
from smolagents import CodeAgent, OpenAIServerModel, ToolCallingAgent

from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context
from sentry_smolagents.benchmark import (
    AgentBuildResult,
    BenchmarkConversation,
    BenchmarkTask,
    GroundTruthCache,
    build_optimized_agent,
    evaluate_answer,
    get_benchmark_conversations,
    get_benchmark_tasks,
)

DEFAULT_MODELS = "openai/gpt-oss-20b,qwen/qwen3.8-27b,openai/gpt-oss-120b"
DEFAULT_AGENTS = "code,tool"
DEFAULT_GROQ_API_BASE = "https://api.groq.com/openai/v1"
MAX_TRANSIENT_RETRIES = 3
BACKOFF_SCHEDULE_SEC = (6.0, 14.0, 28.0)

PRESETS: dict[str, tuple[str, ...]] = {
    "core24": (
        "A01", "A02", "A03", "A04", "A05", "A06",
        "B01", "B02", "B03", "B04", "B05", "B06",
        "C01", "C02", "C03", "C04", "C05", "C06",
        "D01", "D02",
    ),
}

RunKey = tuple[str, str, str, int]  # (model, agent_key, task_id, turn_index)


class SpanCollector:
    """Thread-safe collector fed by Sentry's before_send_span callback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[dict[str, Any]] = []

    def before_send_span(self, span: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._spans.append(span)
        return span

    def pop_all(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._spans)
            self._spans.clear()
            return items


def infer_model_tier(model_id: str) -> str:
    lowered = model_id.lower()
    if any(tok in lowered for tok in ("120b", "70b", "72b", "405b")):
        return "large"
    if any(tok in lowered for tok in ("27b", "32b", "34b")):
        return "medium"
    return "small"


def load_completed_keys(jsonl_path: Path) -> set[RunKey]:
    """Read completed (model, agent_key, task_id, turn_index) keys from an existing runs.jsonl file."""
    completed: set[RunKey] = set()
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            key = (
                str(rec.get("model") or ""),
                str(rec.get("agent_key") or ""),
                str(rec.get("task_id") or ""),
                int(rec.get("turn_index") or 1),
            )
            completed.add(key)
    return completed


def append_run_record(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_workload(
    *,
    categories: list[str] | None = None,
    limit: int | None = None,
    preset: str | None = None,
    task_ids: list[str] | None = None,
) -> tuple[list[BenchmarkTask], list[BenchmarkConversation]]:
    """Select single-turn tasks and multi-turn conversations via task_ids, preset, or categories/limit."""
    requested_ids: list[str] | None = None
    if task_ids:
        requested_ids = [tid.strip().upper() for tid in task_ids if tid.strip()]
    elif preset:
        key = preset.strip().lower()
        if key not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}. Available presets: {sorted(PRESETS.keys())}")
        requested_ids = list(PRESETS[key])

    if requested_ids is not None:
        tasks_map = {t.task_id.upper(): t for t in get_benchmark_tasks(None)}
        convs_map = {c.conversation_key.upper(): c for c in get_benchmark_conversations(None)}
        selected_tasks: list[BenchmarkTask] = []
        selected_convs: list[BenchmarkConversation] = []
        unknown: list[str] = []
        for tid in requested_ids:
            if tid in tasks_map:
                selected_tasks.append(tasks_map[tid])
            elif tid in convs_map:
                selected_convs.append(convs_map[tid])
            else:
                unknown.append(tid)
        if unknown:
            raise ValueError(f"Unknown benchmark task/conversation IDs: {unknown}")
        return selected_tasks, selected_convs

    all_tasks = get_benchmark_tasks(categories)
    all_convs = get_benchmark_conversations(categories)

    if limit is None:
        return all_tasks, all_convs

    max_per_cat = max(0, int(limit))
    counts_by_cat: dict[str, int] = {}
    selected_tasks = []
    for task in all_tasks:
        c = counts_by_cat.get(task.category, 0)
        if c < max_per_cat:
            selected_tasks.append(task)
            counts_by_cat[task.category] = c + 1

    selected_convs = all_convs[:max_per_cat]
    return selected_tasks, selected_convs


def is_tpd_limit_error(exc_or_text: BaseException | str) -> bool:
    """Return True if an exception/message indicates Groq's daily Tokens Per Day (TPD) quota is exhausted."""
    if isinstance(exc_or_text, str):
        text = exc_or_text.lower()
        return "tokens per day (tpd)" in text or "on tokens per day" in text
    text = f"{type(exc_or_text).__name__}: {exc_or_text}".lower()
    if "tokens per day (tpd)" in text or "on tokens per day" in text:
        return True
    cause = getattr(exc_or_text, "__cause__", None)
    return cause is not None and is_tpd_limit_error(cause)


def _is_transient_error(exc: BaseException) -> bool:
    if is_tpd_limit_error(exc):
        return False
    text = f"{type(exc).__name__}: {exc}".lower()
    # Never retry HTTP 413 (payload exceeds hard TPM cap) or HTTP 400 (schema/tool-choice)
    if "413" in text or "request too large" in text or "error code: 400" in text:
        return False
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError)):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and _is_transient_error(cause):
        return True
    transient_markers = (
        "429",
        "rate limit",
        "rate_limit",
        "too many requests",
        "500",
        "502",
        "503",
        "504",
        "internal server error",
        "service unavailable",
        "timed out",
        "timeout",
        "connection error",
        "apiconnectionerror",
        "ratelimiterror",
    )
    return any(marker in text for marker in transient_markers)


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    for candidate in (exc, getattr(exc, "__cause__", None)):
        if candidate is None:
            continue
        response = getattr(candidate, "response", None)
        headers = getattr(response, "headers", None)
        if headers:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if retry_after:
                try:
                    return min(55.0, max(1.0, float(retry_after)) + 1.5)
                except ValueError:
                    pass
        match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", str(candidate), re.IGNORECASE)
        if match:
            try:
                return min(55.0, max(1.0, float(match.group(1))) + 1.5)
            except ValueError:
                pass
    return None


def _make_groq_step_retryer(max_retries: int = MAX_TRANSIENT_RETRIES) -> Any:
    """Step-level retryer that honors Groq's exact Retry-After / try-again seconds on HTTP 429."""

    def _retryer(fn: Any, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt < max_retries and _is_transient_error(exc):
                    wait_sec = _extract_retry_after_seconds(exc) or BACKOFF_SCHEDULE_SEC[
                        min(attempt, len(BACKOFF_SCHEDULE_SEC) - 1)
                    ]
                    print(
                        f"    [STEP RETRY {attempt + 1}/{max_retries}] Transient Groq error "
                        f"({type(exc).__name__}): sleeping {wait_sec:.1f}s..."
                    )
                    time.sleep(wait_sec)
                    continue
                raise

    return _retryer


def _extract_span_metrics(spans: list[dict[str, Any]]) -> dict[str, Any]:
    invoke_spans = [
        s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.invoke_agent"
    ]
    chat_spans = [
        s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.chat"
    ]
    tool_spans = [
        s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.execute_tool"
    ]

    root = invoke_spans[0] if invoke_spans else None
    root_attrs = (root.get("attributes") or {}) if root else {}
    trace_id = root["trace_id"] if root else (spans[0]["trace_id"] if spans else None)

    input_tokens = sum(
        int((s.get("attributes") or {}).get("gen_ai.usage.input_tokens") or 0) for s in chat_spans
    )
    output_tokens = sum(
        int((s.get("attributes") or {}).get("gen_ai.usage.output_tokens") or 0) for s in chat_spans
    )
    total_tokens = sum(
        int((s.get("attributes") or {}).get("gen_ai.usage.total_tokens") or 0) for s in chat_spans
    )
    if total_tokens == 0 and (input_tokens or output_tokens):
        total_tokens = input_tokens + output_tokens

    tool_error_count = root_attrs.get("smolagents.tool_error_count")
    if tool_error_count is None:
        tool_error_count = sum(
            1
            for s in tool_spans
            if s.get("status") == "error"
            and (s.get("attributes") or {}).get("gen_ai.tool.name") != "python_interpreter"
        )

    interpreter_error_count = root_attrs.get("smolagents.interpreter_error_count")
    if interpreter_error_count is None:
        interpreter_error_count = sum(
            1
            for s in tool_spans
            if s.get("status") == "error"
            and (s.get("attributes") or {}).get("gen_ai.tool.name") == "python_interpreter"
        )

    return {
        "trace_id": trace_id,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "turn_steps": int(root_attrs.get("smolagents.turn_steps") or 0),
        "memory_steps_total": int(root_attrs.get("smolagents.memory_steps_total") or 0),
        "chat_calls_count": int(root_attrs.get("smolagents.chat_calls_count") or len(chat_spans)),
        "tool_calls_count": int(root_attrs.get("smolagents.tool_calls_count") or len(tool_spans)),
        "tool_error_count": int(tool_error_count),
        "interpreter_error_count": int(interpreter_error_count),
        "chat_origins": sorted({str((s.get("attributes") or {}).get("sentry.origin")) for s in chat_spans}),
    }


def _create_agent(
    *,
    agent_key: str,
    model_id: str,
    api_key: str,
    api_base: str,
    max_steps: int,
    tool_mode: str,
    agent_name: str,
    prompt: str = "",
    category: str | None = None,
) -> AgentBuildResult:
    return build_optimized_agent(
        agent_key=agent_key,
        model_id=model_id,
        api_key=api_key,
        api_base=api_base,
        max_steps=max_steps,
        tool_mode=tool_mode,
        optimization_profile=tool_mode,
        agent_name=agent_name,
        prompt=prompt,
        category=category,
        step_retryer=_make_groq_step_retryer(MAX_TRANSIENT_RETRIES),
    )


def _execute_turn_with_retries(
    *,
    agent: CodeAgent | ToolCallingAgent,
    prompt: str,
    reset: bool,
    collector: SpanCollector,
    conversation_id: str | None,
    metadata: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]], float, int, Exception | None]:
    retries_used = 0
    last_exc: Exception | None = None
    last_spans: list[dict[str, Any]] = []
    elapsed = 0.0

    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        collector.pop_all()
        t0 = time.perf_counter()
        try:
            with smolagents_trace_context(
                conversation_id=conversation_id,
                metadata=metadata,
                new_trace=True,
            ):
                answer = agent.run(prompt, reset=reset)
            elapsed = time.perf_counter() - t0
            return answer, collector.pop_all(), elapsed, retries_used, None
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            last_exc = exc
            last_spans = collector.pop_all()
            if attempt < MAX_TRANSIENT_RETRIES and _is_transient_error(exc):
                retries_used += 1
                wait_sec = _extract_retry_after_seconds(exc) or BACKOFF_SCHEDULE_SEC[
                    min(attempt, len(BACKOFF_SCHEDULE_SEC) - 1)
                ]
                print(
                    f"    [RETRY {retries_used}/{MAX_TRANSIENT_RETRIES}] Transient error "
                    f"({type(exc).__name__}): sleeping {wait_sec:.1f}s..."
                )
                time.sleep(wait_sec)
                continue
            break

    return None, last_spans, elapsed, retries_used, last_exc


def _extract_memory_step_errors(agent: CodeAgent | ToolCallingAgent, pre_step_count: int) -> tuple[bool, list[str]]:
    steps = getattr(getattr(agent, "memory", None), "steps", None) or []
    turn_steps = steps[pre_step_count:]
    step_errors: list[str] = []
    hit_max_steps = False
    for st in turn_steps:
        err = getattr(st, "error", None)
        if err is not None:
            err_cls = type(err).__name__
            if err_cls == "AgentMaxStepsError":
                hit_max_steps = True
            step_errors.append(f"{err_cls}: {str(err)[:220]}")
    return hit_max_steps, step_errors


def _build_record(
    *,
    args: argparse.Namespace,
    model_id: str,
    agent_key: str,
    agent: CodeAgent | ToolCallingAgent,
    task_id: str,
    category: str,
    turn_index: int,
    conversation_id: str | None,
    answer: Any,
    spans: list[dict[str, Any]],
    elapsed: float,
    retries_used: int,
    exc: Exception | None,
    eval_spec: dict[str, Any],
    gt_cache: GroundTruthCache,
    pre_memory_len: int = 0,
    build_result: AgentBuildResult | None = None,
) -> dict[str, Any]:
    span_metrics = _extract_span_metrics(spans)
    hit_max_steps, step_errors = _extract_memory_step_errors(agent, pre_memory_len)

    if exc is not None:
        status = "error"
        error_type = type(exc).__name__
        error_message = str(exc)[:500]
        passed = False
        score = 0.0
        eval_reason = f"run_error: {error_type}"
        answer_preview = ""
    else:
        status = "ok"
        error_type = None
        error_message = None
        try:
            eval_res = evaluate_answer(eval_spec, answer, cache=gt_cache)
            passed = eval_res.passed
            score = eval_res.score
            eval_reason = eval_res.reason
        except Exception as eval_exc:
            passed = False
            score = 0.0
            eval_reason = f"eval_error: {type(eval_exc).__name__}: {eval_exc}"
        answer_preview = str(answer).replace("\n", " ")[:240]

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_release": args.release,
        "environment": args.environment,
        "tool_mode": args.tool_mode,
        "optimization_profile": args.tool_mode,
        "routed_by": build_result.routing.routed_by if build_result else "fixed",
        "routed_agent_type": build_result.routing.routed_agent_type if build_result else type(agent).__name__,
        "routing_reason": build_result.routing.reason if build_result else None,
        "model": model_id,
        "model_tier": infer_model_tier(model_id),
        "agent_type": "AdaptiveAgent" if agent_key == "adaptive" else type(agent).__name__,
        "agent_key": agent_key,
        "task_id": task_id,
        "category": category,
        "turn_index": turn_index,
        "conversation_id": conversation_id,
        "trace_id": span_metrics["trace_id"],
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
        "hit_max_steps": hit_max_steps,
        "step_errors": step_errors,
        "latency_s": round(elapsed, 3),
        "input_tokens": span_metrics["input_tokens"],
        "output_tokens": span_metrics["output_tokens"],
        "total_tokens": span_metrics["total_tokens"],
        "turn_steps": span_metrics["turn_steps"],
        "memory_steps_total": span_metrics["memory_steps_total"],
        "chat_calls_count": span_metrics["chat_calls_count"],
        "tool_calls_count": span_metrics["tool_calls_count"],
        "tool_error_count": span_metrics["tool_error_count"],
        "interpreter_error_count": span_metrics["interpreter_error_count"],
        "chat_origins": span_metrics["chat_origins"],
        "passed": passed,
        "score": score,
        "eval_reason": eval_reason,
        "answer_preview": answer_preview,
        "retries_used": retries_used,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible smolagents benchmark with Sentry tracing.")
    parser.add_argument("--release", default="v1.0-baseline", help="Sentry release / benchmark version tag.")
    parser.add_argument("--environment", default="benchmark", help="Sentry environment name.")
    parser.add_argument("--models", default=DEFAULT_MODELS, help="Comma-separated Groq model IDs.")
    parser.add_argument("--agents", default=DEFAULT_AGENTS, help="Comma-separated agent types ('code,tool,adaptive').")
    parser.add_argument(
        "--categories",
        default="",
        help="Optional comma-separated categories (simple_lookup,multi_item_aggregation,messy_data_and_edge_cases,multi_turn_conversation).",
    )
    parser.add_argument(
        "--preset",
        default=None,
        choices=sorted(PRESETS.keys()),
        help="Named reproducible workload preset (e.g. 'core24' = 24 balanced turns).",
    )
    parser.add_argument(
        "--task-ids",
        default="",
        help="Comma-separated explicit task/conversation IDs (e.g. 'A01,A02,B01,B02'). Overrides --preset/--categories.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of tasks per category and number of conversations (useful for dry-runs).",
    )
    parser.add_argument("--max-steps", type=int, default=6, help="Max steps per agent turn.")
    parser.add_argument("--delay-sec", type=float, default=2.0, help="Delay in seconds between turns.")
    parser.add_argument("--output-dir", default=None, help="Output directory (defaults to results/<release>).")
    parser.add_argument("--tool-mode", default="v1", choices=["v1", "v2"], help="Tool/optimization mode ('v1' baseline or 'v2' optimized).")
    parser.add_argument("--resume", action="store_true", help="Skip turns already present in runs.jsonl.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)

    sentry_dsn = os.environ.get("SENTRY_DSN")
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not sentry_dsn or not groq_api_key:
        raise RuntimeError("Missing required SENTRY_DSN or GROQ_API_KEY in environment/.env.")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    agents = [a.strip().lower() for a in args.agents.split(",") if a.strip()]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    task_ids = [t.strip() for t in args.task_ids.split(",") if t.strip()] or None

    output_dir = Path(args.output_dir) if args.output_dir else (Path("results") / args.release)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "runs.jsonl"

    completed_keys = load_completed_keys(jsonl_path) if args.resume else set()
    tasks, conversations = select_workload(
        categories=categories,
        limit=args.limit,
        preset=args.preset,
        task_ids=task_ids,
    )

    collector = SpanCollector()
    sentry_sdk.init(
        dsn=sentry_dsn,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        release=args.release,
        environment=args.environment,
        integrations=[SmolagentsIntegration()],
        before_send_span=collector.before_send_span,
    )

    gt_cache = GroundTruthCache()
    executed_turns = 0
    skipped_turns = 0
    total_planned_per_combo = len(tasks) + sum(len(c.turns) for c in conversations)

    print(
        f"=== Starting benchmark release={args.release} env={args.environment} "
        f"models={models} agents={agents} turns_per_combo={total_planned_per_combo} "
        f"resume={args.resume} ==="
    )

    for model_id in models:
        tier = infer_model_tier(model_id)
        tpd_exhausted = False
        for agent_key in agents:
            if tpd_exhausted:
                break
            # 1. Single-turn tasks
            for task in tasks:
                run_key: RunKey = (model_id, agent_key, task.task_id, 1)
                if args.resume and run_key in completed_keys:
                    skipped_turns += 1
                    print(f"[SKIP] {model_id} | {agent_key} | {task.task_id} (already in runs.jsonl)")
                    continue

                if executed_turns > 0 and args.delay_sec > 0:
                    time.sleep(args.delay_sec)

                agent_name = f"bench_{agent_key}_{task.task_id}"
                build_res = _create_agent(
                    agent_key=agent_key,
                    model_id=model_id,
                    api_key=groq_api_key,
                    api_base=DEFAULT_GROQ_API_BASE,
                    max_steps=args.max_steps,
                    tool_mode=args.tool_mode,
                    agent_name=agent_name,
                    prompt=task.prompt,
                    category=task.category,
                )
                agent = build_res.agent
                metadata = {
                    "smolagents.task_id": task.task_id,
                    "smolagents.task_category": task.category,
                    "smolagents.model_tier": tier,
                    "smolagents.benchmark_release": args.release,
                    "smolagents.turn_index": 1,
                    **build_res.span_metadata,
                }
                answer, spans, elapsed, retries_used, exc = _execute_turn_with_retries(
                    agent=agent,
                    prompt=task.prompt,
                    reset=True,
                    collector=collector,
                    conversation_id=None,
                    metadata=metadata,
                )
                if exc is not None and is_tpd_limit_error(exc):
                    print(
                        f"[STOP - TPD EXHAUSTED] {model_id} | {agent_key} | {task.task_id}: "
                        "Groq daily TPD limit reached. Failing fast without recording as agent error; "
                        "re-run with --resume after quota reset."
                    )
                    tpd_exhausted = True
                    sentry_sdk.flush(timeout=15.0)
                    break

                record = _build_record(
                    args=args,
                    model_id=model_id,
                    agent_key=agent_key,
                    agent=agent,
                    task_id=task.task_id,
                    category=task.category,
                    turn_index=1,
                    conversation_id=None,
                    answer=answer,
                    spans=spans,
                    elapsed=elapsed,
                    retries_used=retries_used,
                    exc=exc,
                    eval_spec=task.eval_spec,
                    gt_cache=gt_cache,
                    build_result=build_res,
                )
                append_run_record(jsonl_path, record)
                completed_keys.add(run_key)
                executed_turns += 1
                print(
                    f"[DONE] {model_id} | {agent_key} | {task.task_id} | "
                    f"status={record['status']} passed={record['passed']} "
                    f"latency={record['latency_s']}s tokens={record['total_tokens']} "
                    f"steps={record['turn_steps']} trace={record['trace_id']}"
                )
                if executed_turns % 4 == 0:
                    sentry_sdk.flush(timeout=15.0)

            if tpd_exhausted:
                break

            # 2. Multi-turn conversations (3 turns each with reset=False after turn 1)
            for conv in conversations:
                if tpd_exhausted:
                    break
                conv_keys = [
                    (model_id, agent_key, conv.conversation_key, turn.turn_index)
                    for turn in conv.turns
                ]
                if args.resume and all(k in completed_keys for k in conv_keys):
                    skipped_turns += len(conv.turns)
                    print(
                        f"[SKIP] {model_id} | {agent_key} | {conv.conversation_key} "
                        f"(all {len(conv.turns)} turns already in runs.jsonl)"
                    )
                    continue

                conv_id = f"{args.release}-{conv.conversation_key}-{agent_key}-{uuid.uuid4().hex[:8]}"
                agent_name = f"bench_{agent_key}_{conv.conversation_key}"
                first_turn_prompt = conv.turns[0].prompt if conv.turns else ""
                build_res = _create_agent(
                    agent_key=agent_key,
                    model_id=model_id,
                    api_key=groq_api_key,
                    api_base=DEFAULT_GROQ_API_BASE,
                    max_steps=args.max_steps,
                    tool_mode=args.tool_mode,
                    agent_name=agent_name,
                    prompt=first_turn_prompt,
                    category=conv.category,
                )
                agent = build_res.agent

                for turn in conv.turns:
                    if executed_turns > 0 and args.delay_sec > 0:
                        time.sleep(args.delay_sec)

                    pre_mem_len = 0 if turn.turn_index == 1 else len(getattr(agent.memory, "steps", []) or [])
                    metadata = {
                        "smolagents.task_id": conv.conversation_key,
                        "smolagents.task_category": conv.category,
                        "smolagents.model_tier": tier,
                        "smolagents.benchmark_release": args.release,
                        "smolagents.turn_index": turn.turn_index,
                        **build_res.span_metadata,
                    }
                    answer, spans, elapsed, retries_used, exc = _execute_turn_with_retries(
                        agent=agent,
                        prompt=turn.prompt,
                        reset=(turn.turn_index == 1),
                        collector=collector,
                        conversation_id=conv_id,
                        metadata=metadata,
                    )
                    if exc is not None and is_tpd_limit_error(exc):
                        print(
                            f"[STOP - TPD EXHAUSTED] {model_id} | {agent_key} | "
                            f"{conv.conversation_key}#T{turn.turn_index}: "
                            "Groq daily TPD limit reached. Failing fast without recording as agent error; "
                            "re-run with --resume after quota reset."
                        )
                        tpd_exhausted = True
                        sentry_sdk.flush(timeout=15.0)
                        break

                    record = _build_record(
                        args=args,
                        model_id=model_id,
                        agent_key=agent_key,
                        agent=agent,
                        task_id=conv.conversation_key,
                        category=conv.category,
                        turn_index=turn.turn_index,
                        conversation_id=conv_id,
                        answer=answer,
                        spans=spans,
                        elapsed=elapsed,
                        retries_used=retries_used,
                        exc=exc,
                        eval_spec=turn.eval_spec,
                        gt_cache=gt_cache,
                        pre_memory_len=pre_mem_len,
                        build_result=build_res,
                    )
                    append_run_record(jsonl_path, record)
                    completed_keys.add(
                        (model_id, agent_key, conv.conversation_key, turn.turn_index)
                    )
                    executed_turns += 1
                    print(
                        f"[DONE] {model_id} | {agent_key} | {conv.conversation_key}#T{turn.turn_index} | "
                        f"status={record['status']} passed={record['passed']} "
                        f"latency={record['latency_s']}s tokens={record['total_tokens']} "
                        f"steps={record['turn_steps']} conv={conv_id} trace={record['trace_id']}"
                    )
                    if executed_turns % 4 == 0:
                        sentry_sdk.flush(timeout=15.0)

    sentry_sdk.flush(timeout=15.0)
    print(
        f"\n=== Benchmark complete: executed_turns={executed_turns}, "
        f"skipped_turns={skipped_turns}, checkpoint={jsonl_path} ==="
    )


if __name__ == "__main__":
    main()
