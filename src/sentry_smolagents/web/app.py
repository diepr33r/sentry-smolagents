"""FastAPI Web Demo server for interactive V1 vs V2 smolagents Sentry tracing and benchmark analytics."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Literal

import sentry_sdk
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from smolagents.models import Model

from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context
from sentry_smolagents.benchmark import (
    AgentBuildResult,
    GroundTruthCache,
    build_optimized_agent,
    evaluate_answer,
    get_benchmark_conversations,
    get_benchmark_tasks,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_GROQ_API_BASE = "https://api.groq.com/openai/v1"
DEFAULT_SENTRY_ORG_SLUG = "quangdiep"

HERO_TASK_IDS: tuple[str, ...] = ("B01", "B05", "C02", "D02")
AVAILABLE_MODELS: tuple[dict[str, str], ...] = (
    {"id": "openai/gpt-oss-120b", "label": "openai/gpt-oss-120b (Large · 120B)", "tier": "large"},
    {"id": "qwen/qwen3.8-27b", "label": "qwen/qwen3.8-27b (Medium · 27B)", "tier": "medium"},
    {"id": "openai/gpt-oss-20b", "label": "openai/gpt-oss-20b (Small · 20B)", "tier": "small"},
)
AVAILABLE_MODES: tuple[dict[str, str], ...] = (
    {"id": "v2_adaptive", "label": "V2 Optimized · Adaptive Router", "profile": "v2", "agent_key": "adaptive"},
    {"id": "v2_code", "label": "V2 Optimized · CodeAgent", "profile": "v2", "agent_key": "code"},
    {"id": "v2_tool", "label": "V2 Optimized · ToolCallingAgent", "profile": "v2", "agent_key": "tool"},
    {"id": "v1_code", "label": "V1 Baseline · CodeAgent", "profile": "v1", "agent_key": "code"},
    {"id": "v1_tool", "label": "V1 Baseline · ToolCallingAgent", "profile": "v1", "agent_key": "tool"},
)

MODE_MAP: dict[str, tuple[str, str]] = {
    "v1_code": ("v1", "code"),
    "v1_tool": ("v1", "tool"),
    "v2_code": ("v2", "code"),
    "v2_tool": ("v2", "tool"),
    "v2_adaptive": ("v2", "adaptive"),
}


class WebSpanRingBuffer:
    """Thread-safe bounded span buffer populated via Sentry's before_send_span."""

    def __init__(self, maxlen: int = 500) -> None:
        self._lock = threading.Lock()
        self._spans: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def before_send_span(self, span: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._spans.append(span)
        return span

    def get_spans_for_run(self, web_run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            all_spans = list(self._spans)
        trace_id: str | None = None
        for sp in reversed(all_spans):
            attrs = sp.get("attributes") or {}
            if attrs.get("smolagents.web_run_id") == web_run_id:
                trace_id = sp.get("trace_id")
                break
        if not trace_id:
            return []
        return [sp for sp in all_spans if sp.get("trace_id") == trace_id]


def _extract_web_span_metrics(spans: list[dict[str, Any]]) -> dict[str, Any]:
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

    in_tok = sum(int((s.get("attributes") or {}).get("gen_ai.usage.input_tokens") or 0) for s in chat_spans)
    out_tok = sum(int((s.get("attributes") or {}).get("gen_ai.usage.output_tokens") or 0) for s in chat_spans)
    tot_tok = sum(int((s.get("attributes") or {}).get("gen_ai.usage.total_tokens") or 0) for s in chat_spans)
    if tot_tok == 0 and (in_tok or out_tok):
        tot_tok = in_tok + out_tok

    tool_errors = root_attrs.get("smolagents.tool_error_count")
    if tool_errors is None:
        tool_errors = sum(
            1
            for s in tool_spans
            if s.get("status") == "error"
            and (s.get("attributes") or {}).get("gen_ai.tool.name") != "python_interpreter"
        )
    interp_errors = root_attrs.get("smolagents.interpreter_error_count")
    if interp_errors is None:
        interp_errors = sum(
            1
            for s in tool_spans
            if s.get("status") == "error"
            and (s.get("attributes") or {}).get("gen_ai.tool.name") == "python_interpreter"
        )

    return {
        "trace_id": trace_id,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "steps": int(root_attrs.get("smolagents.turn_steps") or 0),
        "tool_calls": int(root_attrs.get("smolagents.tool_calls_count") or len(tool_spans)),
        "tool_errors": int(tool_errors),
        "interpreter_errors": int(interp_errors),
        "chat_origins": sorted({str((s.get("attributes") or {}).get("sentry.origin")) for s in chat_spans}),
    }


def _sentry_org_slug() -> str:
    return (os.environ.get("SENTRY_ORG_SLUG") or DEFAULT_SENTRY_ORG_SLUG).strip() or DEFAULT_SENTRY_ORG_SLUG


def build_sentry_trace_url(trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    return f"https://{_sentry_org_slug()}.sentry.io/explore/traces/trace/{trace_id}/"


def _read_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, Any] = {}
            for key, val in row.items():
                if val is None or val == "":
                    parsed[key] = val
                    continue
                try:
                    if "." in val:
                        parsed[key] = float(val)
                    else:
                        parsed[key] = int(val)
                except ValueError:
                    parsed[key] = val
            rows.append(parsed)
    return rows


def _read_top_traces(runs_jsonl: Path, limit: int = 8) -> list[dict[str, Any]]:
    if not runs_jsonl.exists():
        return []
    records: list[dict[str, Any]] = []
    with runs_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    if not records:
        return []

    def _rank(rec: dict[str, Any]) -> tuple[int, int, float]:
        err_w = (
            (1 if rec.get("status") != "ok" else 0)
            + int(rec.get("tool_error_count") or 0)
            + int(rec.get("interpreter_error_count") or 0)
        )
        return (int(rec.get("total_tokens") or 0) + err_w * 4000, err_w, float(rec.get("latency_s") or 0.0))

    top = sorted(records, key=_rank, reverse=True)[:limit]
    return [
        {
            "model": r.get("model"),
            "agent_type": r.get("agent_type"),
            "task_id": r.get("task_id"),
            "turn_index": r.get("turn_index", 1),
            "status": r.get("status"),
            "passed": r.get("passed"),
            "total_tokens": r.get("total_tokens", 0),
            "latency_s": r.get("latency_s", 0.0),
            "turn_steps": r.get("turn_steps", 0),
            "trace_id": r.get("trace_id"),
            "sentry_trace_url": build_sentry_trace_url(r.get("trace_id")),
            "conversation_id": r.get("conversation_id"),
            "error_message": (r.get("error_message") or "")[:140] or None,
        }
        for r in top
    ]


class RunRequest(BaseModel):
    task_id: str | None = Field(default=None, description="Optional benchmark task or conversation ID (e.g. 'B01', 'D02').")
    custom_prompt: str | None = Field(default=None, description="Free-form prompt (used when task_id is omitted).")
    turn_index: int = Field(default=1, ge=1, le=10, description="Turn index for multi-turn conversations.")
    model: str = Field(default="openai/gpt-oss-120b", description="Groq model ID.")
    mode: Literal["v1_code", "v1_tool", "v2_code", "v2_tool", "v2_adaptive"] = Field(
        default="v2_adaptive",
        description="Execution mode combining optimization profile and agent architecture.",
    )
    conversation_id: str | None = Field(default=None, description="Optional shared gen_ai.conversation.id for multi-turn memory.")
    max_steps: int = Field(default=6, ge=1, le=12)


ModelFactory = Callable[[str, str], Model]


def create_app(
    *,
    results_root: Path = RESULTS_ROOT,
    init_sentry: bool = True,
    model_factory: ModelFactory | None = None,
    tools_factory: Callable[[str], list[Any]] | None = None,
) -> FastAPI:
    """Create the FastAPI Web Demo application (injectable factories for offline tests)."""
    load_dotenv()

    span_buffer = WebSpanRingBuffer()
    run_lock = threading.Lock()
    conv_sessions: dict[tuple[str, str, str], AgentBuildResult] = {}
    gt_cache = GroundTruthCache()

    def _ensure_sentry_initialized() -> None:
        if not init_sentry:
            return
        sentry_dsn = os.environ.get("SENTRY_DSN")
        if not sentry_dsn:
            return
        sentry_sdk.init(
            dsn=sentry_dsn,
            traces_sample_rate=1.0,
            data_collection={"gen_ai": {"inputs": True, "outputs": True}},
            release="v2.0-optimized",
            environment=os.environ.get("SENTRY_ENVIRONMENT", "demo"),
            integrations=[SmolagentsIntegration()],
            before_send_span=span_buffer.before_send_span,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _ensure_sentry_initialized()
        yield
        if init_sentry:
            sentry_sdk.flush(timeout=5.0)

    fastapi_app = FastAPI(
        title="Sentry × smolagents Tracing Demo",
        version="2.0.0",
        description="Live Playground & Benchmark Analytics for sentry-smolagents.",
        lifespan=lifespan,
    )
    fastapi_app.state.span_buffer = span_buffer

    single_tasks = get_benchmark_tasks(None)
    conversations = get_benchmark_conversations(None)
    tasks_by_id = {t.task_id.upper(): t for t in single_tasks}
    convs_by_id = {c.conversation_key.upper(): c for c in conversations}

    @fastapi_app.get("/")
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="Frontend index.html not found.")
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @fastapi_app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "sentry_configured": bool(os.environ.get("SENTRY_DSN")),
            "groq_configured": bool(os.environ.get("GROQ_API_KEY")),
            "sentry_org_slug": _sentry_org_slug(),
        }

    @fastapi_app.get("/api/tasks")
    def list_tasks() -> dict[str, Any]:
        hero_items: list[dict[str, Any]] = []
        for hid in HERO_TASK_IDS:
            if hid in tasks_by_id:
                t = tasks_by_id[hid]
                hero_items.append(
                    {
                        "id": t.task_id,
                        "kind": "single",
                        "category": t.category,
                        "prompt": t.prompt,
                    }
                )
            elif hid in convs_by_id:
                c = convs_by_id[hid]
                hero_items.append(
                    {
                        "id": c.conversation_key,
                        "kind": "conversation",
                        "category": c.category,
                        "turns": [{"turn_index": tn.turn_index, "prompt": tn.prompt} for tn in c.turns],
                    }
                )

        return {
            "hero_tasks": hero_items,
            "tasks": [
                {
                    "id": t.task_id,
                    "kind": "single",
                    "category": t.category,
                    "prompt": t.prompt,
                }
                for t in single_tasks
            ],
            "conversations": [
                {
                    "id": c.conversation_key,
                    "kind": "conversation",
                    "category": c.category,
                    "turns": [{"turn_index": tn.turn_index, "prompt": tn.prompt} for tn in c.turns],
                }
                for c in conversations
            ],
            "models": list(AVAILABLE_MODELS),
            "modes": list(AVAILABLE_MODES),
            "sentry_org_slug": _sentry_org_slug(),
        }

    @fastapi_app.get("/api/results")
    def get_results() -> dict[str, Any]:
        releases_out: dict[str, Any] = {}
        for rel_name in ("v1.0-baseline", "v2.0-optimized"):
            rel_dir = results_root / rel_name
            summary_csv = rel_dir / "summary.csv"
            runs_jsonl = rel_dir / "runs.jsonl"
            all_rows = _read_csv_rows(summary_csv)
            overall = [
                r
                for r in all_rows
                if r.get("scope") == "overall" or str(r.get("category") or "").upper() == "ALL"
            ]
            by_category = [
                r
                for r in all_rows
                if r.get("scope") == "category"
                or (r.get("scope") is None and str(r.get("category") or "").upper() != "ALL")
            ]
            releases_out[rel_name] = {
                "available": bool(all_rows),
                "overall": overall,
                "by_category": by_category,
                "top_traces": _read_top_traces(runs_jsonl, limit=8),
                "total_turns": sum(int(r.get("turns") or 0) for r in overall),
            }
        return {
            "sentry_org_slug": _sentry_org_slug(),
            "releases": releases_out,
        }

    @fastapi_app.post("/api/run")
    def run_agent_endpoint(req: RunRequest) -> dict[str, Any]:
        profile, agent_key = MODE_MAP[req.mode]
        release_tag = "v1.0-baseline" if profile == "v1" else "v2.0-optimized"

        # Resolve prompt, category, eval_spec
        prompt = (req.custom_prompt or "").strip()
        category: str | None = None
        eval_spec: dict[str, Any] | None = None
        task_label = "custom"

        if req.task_id:
            tid = req.task_id.strip().upper()
            if tid in tasks_by_id:
                task_obj = tasks_by_id[tid]
                prompt = prompt or task_obj.prompt
                category = task_obj.category
                eval_spec = task_obj.eval_spec
                task_label = task_obj.task_id
            elif tid in convs_by_id:
                conv_obj = convs_by_id[tid]
                turn_obj = next((tn for tn in conv_obj.turns if tn.turn_index == req.turn_index), None)
                if turn_obj is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Conversation {tid} has no turn_index={req.turn_index}.",
                    )
                prompt = prompt or turn_obj.prompt
                category = conv_obj.category
                eval_spec = turn_obj.eval_spec
                task_label = conv_obj.conversation_key
            else:
                raise HTTPException(status_code=404, detail=f"Unknown task_id: {req.task_id}")

        if not prompt:
            raise HTTPException(status_code=400, detail="Either task_id or a non-empty custom_prompt is required.")

        groq_api_key = os.environ.get("GROQ_API_KEY")
        if model_factory is None and not groq_api_key:
            raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured in the server environment.")

        conv_id = (req.conversation_id or "").strip() or None
        session_key = (conv_id, req.model, req.mode) if conv_id else None
        web_run_id = uuid.uuid4().hex

        with run_lock:
            is_followup = bool(session_key and session_key in conv_sessions and req.turn_index > 1)
            if is_followup and session_key is not None:
                build_res = conv_sessions[session_key]
            else:
                base_model = model_factory(req.model, profile) if model_factory is not None else None
                custom_tools = tools_factory(profile) if tools_factory is not None else None
                build_res = build_optimized_agent(
                    agent_key=agent_key,
                    model_id=req.model,
                    api_key=groq_api_key,
                    api_base=DEFAULT_GROQ_API_BASE,
                    max_steps=req.max_steps,
                    tool_mode=profile,
                    optimization_profile=profile,
                    agent_name=f"demo_{req.mode}_{task_label}",
                    prompt=prompt,
                    category=category,
                    base_model=base_model,
                    tools=custom_tools,
                )
                if session_key is not None:
                    conv_sessions[session_key] = build_res

            agent = build_res.agent
            client = sentry_sdk.get_client()
            prev_release = client.options.get("release") if client and hasattr(client, "options") else None
            if client and hasattr(client, "options"):
                client.options["release"] = release_tag

            metadata: dict[str, Any] = {
                "smolagents.web_run_id": web_run_id,
                "smolagents.task_id": task_label,
                "smolagents.task_category": category or "custom_prompt",
                "smolagents.benchmark_release": release_tag,
                "smolagents.turn_index": req.turn_index,
                **build_res.span_metadata,
            }

            errors: list[str] = []
            answer: Any = None
            status = "ok"
            t0 = time.perf_counter()
            try:
                with smolagents_trace_context(
                    conversation_id=conv_id,
                    metadata=metadata,
                    new_trace=True,
                ) as scope:
                    scope.set_tag("benchmark_release", release_tag)
                    scope.set_tag("optimization_profile", profile)
                    answer = agent.run(prompt, reset=(not is_followup))
            except Exception as exc:
                status = "error"
                errors.append(f"{type(exc).__name__}: {str(exc)[:400]}")
            finally:
                elapsed = round(time.perf_counter() - t0, 3)
                sentry_sdk.flush(timeout=10.0)
                if client and hasattr(client, "options") and prev_release is not None:
                    client.options["release"] = prev_release

        spans = span_buffer.get_spans_for_run(web_run_id)
        metrics = _extract_web_span_metrics(spans)
        trace_id = metrics["trace_id"]

        eval_passed: bool | None = None
        eval_reason: str | None = None
        if status == "ok" and eval_spec is not None:
            try:
                eval_res = evaluate_answer(eval_spec, answer, cache=gt_cache)
                eval_passed = eval_res.passed
                eval_reason = eval_res.reason
            except Exception as eval_exc:
                eval_passed = False
                eval_reason = f"eval_error: {type(eval_exc).__name__}: {eval_exc}"

        return {
            "answer": "" if answer is None else str(answer),
            "status": status,
            "trace_id": trace_id,
            "sentry_trace_url": build_sentry_trace_url(trace_id),
            "conversation_id": conv_id,
            "release": release_tag,
            "model": req.model,
            "mode": req.mode,
            "optimization_profile": profile,
            "routed_by": build_res.routing.routed_by,
            "routed_agent_type": build_res.routing.routed_agent_type,
            "routing_reason": build_res.routing.reason,
            "latency_s": elapsed,
            "input_tokens": metrics["input_tokens"],
            "output_tokens": metrics["output_tokens"],
            "total_tokens": metrics["total_tokens"],
            "steps": metrics["steps"],
            "tool_calls": metrics["tool_calls"],
            "tool_errors": metrics["tool_errors"],
            "interpreter_errors": metrics["interpreter_errors"],
            "errors": errors,
            "eval_passed": eval_passed,
            "eval_reason": eval_reason,
        }

    return fastapi_app


app = create_app()
