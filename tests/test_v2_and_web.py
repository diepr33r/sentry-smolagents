"""Unit tests verifying all 5 V2 optimizations and the FastAPI Web Demo UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import sentry_sdk
from fastapi.testclient import TestClient
from smolagents import CodeAgent, ToolCallingAgent
from smolagents.models import ChatMessage, Model, TokenUsage

from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context
from sentry_smolagents.benchmark import (
    QWEN_V2_MAX_TOKENS,
    V2_AUTHORIZED_IMPORTS,
    V2_MAX_PRINT_OUTPUTS_LENGTH,
    AdaptiveAgentRouter,
    V2ModelAdapter,
    build_benchmark_tools,
    build_optimized_agent,
    project_hn_item_v2,
    project_npm_v2,
    project_pypi_v2,
    project_weather_v2,
    read_oss_audit_csv_v2_text,
)
from sentry_smolagents.web.app import create_app


class _RecordingMockModel(Model):
    """Offline mock smolagents Model that records received kwargs and returns scripted responses."""

    def __init__(
        self,
        model_id: str,
        responses: list[ChatMessage],
        *,
        api_base: str = "https://api.groq.com/openai/v1",
    ) -> None:
        super().__init__(model_id=model_id)
        self.api_base = api_base
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[Any],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Any] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        self.calls.append(
            {
                "messages": messages,
                "tools_to_call_from": tools_to_call_from,
                "kwargs": dict(kwargs),
            }
        )
        if not self._responses:
            return ChatMessage(
                role="assistant",
                content="fallback-done",
                token_usage=TokenUsage(input_tokens=10, output_tokens=5),
            )
        return self._responses.pop(0)


def _init_inmemory_sentry() -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []

    def _collect_span(span: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
        spans.append(span)
        return span

    sentry_sdk.init(
        dsn="http://public@example.com/1",
        transport=lambda _envelope: None,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[SmolagentsIntegration()],
        before_send_span=_collect_span,
    )
    return spans


def test_fix1_v2_tool_output_projections_compact_and_accurate() -> None:
    # PyPI projection drops long description + hundreds of release keys
    raw_pypi = {
        "info": {
            "name": "sentry-sdk",
            "version": "3.1.0",
            "requires_python": ">=3.8",
            "license": "MIT License\nPermission is hereby granted...",
            "summary": "Python client for Sentry (https://sentry.io) " + ("x" * 200),
            "description": "HUGE README " * 500,
        },
        "releases": {f"1.0.{i}": [] for i in range(300)},
        "urls": [{"upload_time_iso_8601": "2026-12-01T10:20:30Z"}],
    }
    proj_pypi = project_pypi_v2(raw_pypi, "sentry-sdk")
    assert set(proj_pypi.keys()) == {
        "name",
        "version",
        "requires_python",
        "license",
        "release_count",
        "latest_release_date",
        "summary",
    }
    assert proj_pypi["release_count"] == 300
    assert proj_pypi["latest_release_date"] == "2026-12-01"
    assert proj_pypi["license"] == "MIT License"
    assert len(proj_pypi["summary"]) <= 160
    assert len(json.dumps(proj_pypi)) < 500

    # npm projection drops dist/scripts/maintainers
    raw_npm = {
        "metadata": {
            "name": "zod",
            "version": "3.24.0",
            "license": "MIT",
            "description": "TypeScript-first schema validation with static type inference",
            "dependencies": {"a": "1.0.0", "b": "2.0.0"},
            "dist": {"shasum": "abc", "integrity": "sha512-" + "z" * 1000},
        },
        "monthly_downloads": 12345678,
    }
    proj_npm = project_npm_v2(raw_npm, "zod")
    assert proj_npm["dependencies_count"] == 2
    assert proj_npm["monthly_downloads"] == 12345678
    assert "dist" not in proj_npm

    # Weather projection keeps daily and collapses 72 hourly arrays into hourly_summary
    raw_weather = {
        "latitude": 35.68,
        "longitude": 139.65,
        "timezone": "UTC",
        "daily": {
            "time": ["2026-12-13", "2026-12-14"],
            "temperature_2m_max": [14.2, 16.5],
            "temperature_2m_min": [5.1, 6.0],
        },
        "hourly": {
            "time": [f"2026-12-13T{h:02d}:00" for h in range(24)],
            "temperature_2m": [10.0 + (h % 6) for h in range(24)],
            "precipitation_probability": [5 * (h % 5) for h in range(24)],
        },
    }
    proj_weather = project_weather_v2(raw_weather)
    assert "hourly" not in proj_weather
    assert proj_weather["daily"]["temperature_2m_max"][1] == 16.5
    hs = proj_weather["hourly_summary"]
    assert hs["hours_count"] == 24
    assert hs["max_temp"] == 15.0
    assert hs["min_temp"] == 10.0
    assert hs["avg_temp"] == 12.5
    assert hs["max_precip_prob"] == 20
    assert hs["peak_temp_time"] == "2026-12-13T05:00"

    # HN projection normalizes has_url and drops kids/text bloat
    proj_story = project_hn_item_v2(
        {"id": 123, "type": "story", "title": "Ask HN", "by": "alice", "score": 99, "kids": list(range(200))}
    )
    assert proj_story["has_url"] is False
    assert proj_story["url"] is None
    assert "kids" not in proj_story

    # CSV V2 supports case-insensitive & 'all' filter while preserving messy cells
    all_csv = read_oss_audit_csv_v2_text("ALL")
    ai_csv = read_oss_audit_csv_v2_text("AI_AGENTS")
    assert "sentry-sdk" in all_csv
    assert "smolagents" in ai_csv
    assert "N/A" in ai_csv

    # V2 tools keep identical names to V1 tools
    v1_names = [t.name for t in build_benchmark_tools("v1")]
    v2_names = [t.name for t in build_benchmark_tools("v2")]
    assert v1_names == v2_names


def test_fix2_and_fix3_v2_model_adapter_budget_tool_choice_and_single_chat_span() -> None:
    spans = _init_inmemory_sentry()

    # Plain-text response on ToolCallingAgent (with <think> block) should be wrapped into final_answer
    mock_inner = _RecordingMockModel(
        model_id="qwen/qwen3.8-27b",
        responses=[
            ChatMessage(
                role="assistant",
                content="<think>internal reasoning</think>\nFinal computed answer: 42",
                tool_calls=None,
                token_usage=TokenUsage(input_tokens=150, output_tokens=30),
            )
        ],
    )
    build = build_optimized_agent(
        agent_key="tool",
        model_id="qwen/qwen3.8-27b",
        tool_mode="v2",
        optimization_profile="v2",
        agent_name="test_v2_tool",
        base_model=mock_inner,
        tools=[],
    )
    assert isinstance(build.agent, ToolCallingAgent)
    assert isinstance(build.agent.model, V2ModelAdapter)
    assert build.span_metadata["smolagents.v2_max_tokens"] == QWEN_V2_MAX_TOKENS

    with smolagents_trace_context(metadata=build.span_metadata, new_trace=True):
        out = build.agent.run("What is the answer?")

    assert "42" in str(out)
    assert "<think>" not in str(out)
    assert len(mock_inner.calls) == 1
    assert mock_inner.calls[0]["kwargs"]["max_tokens"] == QWEN_V2_MAX_TOKENS
    assert mock_inner.calls[0]["kwargs"]["tool_choice"] == "auto"

    # Must produce exactly ONE gen_ai.chat span (zero duplicate spans from V2ModelAdapter wrapping)
    chat_spans = [s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.chat"]
    assert len(chat_spans) == 1
    chat_attrs = chat_spans[0]["attributes"]
    assert chat_attrs["smolagents.v2_max_tokens"] == QWEN_V2_MAX_TOKENS
    assert chat_attrs["smolagents.v2_tool_choice"] == "auto"
    assert chat_attrs["smolagents.v2_plain_text_fallback"] is True
    assert chat_attrs["gen_ai.provider.name"] == "groq"


def test_fix4_code_agent_sandbox_hardening_and_code_mode_strips_tools() -> None:
    mock_inner = _RecordingMockModel(
        model_id="openai/gpt-oss-120b",
        responses=[
            ChatMessage(
                role="assistant",
                content="<code>import statistics, re, datetime\nfinal_answer(statistics.median([1, 5, 9]))</code>",
                token_usage=TokenUsage(input_tokens=100, output_tokens=25),
            )
        ],
    )
    build = build_optimized_agent(
        agent_key="code",
        model_id="openai/gpt-oss-120b",
        tool_mode="v2",
        optimization_profile="v2",
        base_model=mock_inner,
        tools=[],
    )
    assert isinstance(build.agent, CodeAgent)
    assert build.agent.max_print_outputs_length == V2_MAX_PRINT_OUTPUTS_LENGTH
    for mod in V2_AUTHORIZED_IMPORTS:
        assert mod in build.agent.additional_authorized_imports

    out = build.agent.run("Compute median of 1, 5, 9")
    assert out == 5
    # CodeAgent mode must never forward tools_to_call_from or tool_choice
    assert mock_inner.calls[0]["tools_to_call_from"] is None
    assert "tool_choice" not in mock_inner.calls[0]["kwargs"]


def test_fix5_adaptive_agent_router_rules() -> None:
    router = AdaptiveAgentRouter()

    # Small model gpt-oss-20b always routes to ToolCallingAgent even for aggregation tasks
    d_small = router.route(
        "Compare 5 PyPI packages and compute average",
        model_id="openai/gpt-oss-20b",
        category="multi_item_aggregation",
    )
    assert d_small.agent_key == "tool"
    assert d_small.routed_agent_type == "ToolCallingAgent"
    assert d_small.routed_by == "adaptive_v2"
    assert d_small.reason == "small_model_code_incompatible"

    # Multi-item aggregation & messy data route to CodeAgent on capable models
    d_agg = router.route("Compare 5 packages", model_id="openai/gpt-oss-120b", category="multi_item_aggregation")
    assert d_agg.agent_key == "code"
    assert d_agg.routed_agent_type == "CodeAgent"

    d_messy = router.route("Parse messy CSV", model_id="qwen/qwen3.8-27b", category="messy_data_and_edge_cases")
    assert d_messy.agent_key == "code"

    # Simple lookup routes to ToolCallingAgent
    d_simple = router.route("Look up sentry-sdk version", model_id="openai/gpt-oss-120b", category="simple_lookup")
    assert d_simple.agent_key == "tool"

    # Free-form prompt heuristic (no category)
    d_free_agg = router.route(
        "Compare 'sentry-sdk', 'httpx', and 'pytest' and rank them by release count",
        model_id="openai/gpt-oss-120b",
    )
    assert d_free_agg.agent_key == "code"

    d_free_lookup = router.route("What is the latest version of httpx?", model_id="openai/gpt-oss-120b")
    assert d_free_lookup.agent_key == "tool"


def test_web_demo_endpoints_and_mocked_run_api(tmp_path: Path) -> None:
    # Prepare fake results CSV to verify /api/results reads real files dynamically
    v1_dir = tmp_path / "v1.0-baseline"
    v1_dir.mkdir(parents=True)
    (v1_dir / "summary.csv").write_text(
        "model,agent_type,category,turns,passed,pass_rate_pct,error_runs,p50_latency_s,p95_latency_s,"
        "avg_latency_s,total_input_tokens,avg_input_tokens,total_output_tokens,avg_output_tokens,"
        "total_tokens,avg_tokens,avg_steps,tool_calls,tool_errors,interpreter_errors,tool_error_rate_pct\n"
        "openai/gpt-oss-120b,CodeAgent,ALL,24,8,33.3,9,21.6,97.5,35.0,182455,7602.3,21858,910.8,"
        "204313,8513.0,2.58,103,1,5,5.8\n"
        "openai/gpt-oss-120b,CodeAgent,multi_item_aggregation,6,4,66.7,1,10.6,52.8,19.5,26391,4398.5,5108,851.3,"
        "31499,5249.8,1.67,44,0,1,2.3\n",
        encoding="utf-8",
    )

    def _mock_factory(model_id: str, _profile: str) -> Model:
        return _RecordingMockModel(
            model_id=model_id,
            responses=[
                ChatMessage(
                    role="assistant",
                    content="<code>final_answer('sentry-sdk has 373 releases')</code>",
                    token_usage=TokenUsage(input_tokens=210, output_tokens=45),
                ),
                ChatMessage(
                    role="assistant",
                    content="sentry-sdk version is 3.1.0",
                    tool_calls=None,
                    token_usage=TokenUsage(input_tokens=180, output_tokens=20),
                ),
            ],
        )

    web_app = create_app(
        results_root=tmp_path,
        init_sentry=False,
        model_factory=_mock_factory,
        tools_factory=lambda _mode: [],
    )
    # Hook Sentry in-memory transport directly into app's span_buffer for end-to-end trace_id verification
    sentry_sdk.init(
        dsn="http://public@example.com/1",
        transport=lambda _envelope: None,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[SmolagentsIntegration()],
        before_send_span=web_app.state.span_buffer.before_send_span,
    )

    client = TestClient(web_app)

    # 1. GET /
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Sentry × smolagents" in r_index.text

    # 2. GET /api/tasks
    r_tasks = client.get("/api/tasks")
    assert r_tasks.status_code == 200
    tasks_payload = r_tasks.json()
    assert [h["id"] for h in tasks_payload["hero_tasks"]] == ["B01", "B05", "C02", "D02"]
    assert len(tasks_payload["tasks"]) == 28
    assert len(tasks_payload["conversations"]) == 4

    # 3. GET /api/results
    r_results = client.get("/api/results")
    assert r_results.status_code == 200
    res_payload = r_results.json()
    assert res_payload["releases"]["v1.0-baseline"]["available"] is True
    assert res_payload["releases"]["v1.0-baseline"]["total_turns"] == 24
    assert res_payload["releases"]["v2.0-optimized"]["available"] is False

    # 4. POST /api/run (v2_adaptive with aggregation prompt -> routes to CodeAgent)
    r_run = client.post(
        "/api/run",
        json={
            "custom_prompt": "Compare 5 PyPI packages and report highest release_count",
            "model": "openai/gpt-oss-120b",
            "mode": "v2_adaptive",
            "conversation_id": "demo-thread-123",
        },
    )
    assert r_run.status_code == 200
    run_data = r_run.json()
    assert run_data["status"] == "ok"
    assert "373" in run_data["answer"]
    assert run_data["release"] == "v2.0-optimized"
    assert run_data["routed_by"] == "adaptive_v2"
    assert run_data["routed_agent_type"] == "CodeAgent"
    assert run_data["trace_id"] is not None
    assert run_data["sentry_trace_url"].endswith(f"/explore/traces/trace/{run_data['trace_id']}/")
    assert run_data["input_tokens"] == 210
    assert run_data["output_tokens"] == 45
    assert run_data["total_tokens"] == 255
    assert run_data["conversation_id"] == "demo-thread-123"
