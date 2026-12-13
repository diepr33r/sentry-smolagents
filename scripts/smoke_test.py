"""Real end-to-end smoke test running smolagents against Groq and flushing traces to Sentry."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Any

import httpx
import sentry_sdk
from dotenv import load_dotenv
from smolagents import CodeAgent, OpenAIServerModel, ToolCallingAgent, tool

from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context


@tool
def get_pypi_package_info(package_name: str) -> str:
    """Fetch package metadata and latest version from the public PyPI JSON API.

    Returns a JSON string with keys: 'name', 'latest_version', 'requires_python', 'summary'.

    Args:
        package_name: Exact PyPI package name (for example, 'sentry-sdk' or 'smolagents').
    """
    clean_name = package_name.strip()
    url = f"https://pypi.org/pypi/{clean_name}/json"
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url, headers={"Accept": "application/json"})
        resp.raise_for_status()
        data = resp.json()

    info = data.get("info", {})
    payload = {
        "name": info.get("name", clean_name),
        "latest_version": info.get("version"),
        "requires_python": info.get("requires_python"),
        "summary": info.get("summary"),
    }
    return json.dumps(payload, ensure_ascii=False)


class SpanCollector:
    """Thread-safe collector fed by Sentry's before_send_span hook."""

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


def _summarize_run(
    label: str,
    spans: list[dict[str, Any]],
    wall_seconds: float,
    answer: Any,
) -> dict[str, Any]:
    invoke_spans = [
        s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.invoke_agent"
    ]
    chat_spans = [
        s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.chat"
    ]
    tool_spans = [
        s for s in spans if (s.get("attributes") or {}).get("sentry.op") == "gen_ai.execute_tool"
    ]

    trace_id = invoke_spans[0]["trace_id"] if invoke_spans else (spans[0]["trace_id"] if spans else "N/A")
    conv_id = None
    if invoke_spans:
        conv_id = (invoke_spans[0].get("attributes") or {}).get("gen_ai.conversation.id")

    input_tokens = sum(
        int((s.get("attributes") or {}).get("gen_ai.usage.input_tokens") or 0) for s in chat_spans
    )
    output_tokens = sum(
        int((s.get("attributes") or {}).get("gen_ai.usage.output_tokens") or 0) for s in chat_spans
    )
    total_tokens = sum(
        int((s.get("attributes") or {}).get("gen_ai.usage.total_tokens") or 0) for s in chat_spans
    )

    chat_origins = sorted({str((s.get("attributes") or {}).get("sentry.origin")) for s in chat_spans})
    tool_names = [
        (s.get("attributes") or {}).get("gen_ai.tool.name") for s in tool_spans
    ]

    return {
        "label": label,
        "trace_id": trace_id,
        "conversation_id": conv_id,
        "latency_s": round(wall_seconds, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "invoke_spans": len(invoke_spans),
        "chat_spans": len(chat_spans),
        "chat_origins": chat_origins,
        "tool_spans": len(tool_spans),
        "tool_names": tool_names,
        "answer": str(answer),
    }


def main() -> None:
    load_dotenv()

    sentry_dsn = os.environ.get("SENTRY_DSN")
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not sentry_dsn or not groq_api_key:
        raise RuntimeError("Missing required SENTRY_DSN or GROQ_API_KEY in environment/.env.")

    small_model_id = os.environ.get("GROQ_MODEL_SMALL") or "openai/gpt-oss-20b"
    large_model_id = os.environ.get("GROQ_MODEL_LARGE") or "openai/gpt-oss-120b"
    environment = os.environ.get("SENTRY_ENVIRONMENT") or "dev"
    release = os.environ.get("SENTRY_RELEASE") or "v0.1-smoke"

    collector = SpanCollector()
    # Note: sentry-sdk 3.1.0 replaced `send_default_pii` with `data_collection`.
    sentry_sdk.init(
        dsn=sentry_dsn,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        release=release,
        environment=environment,
        integrations=[SmolagentsIntegration()],
        before_send_span=collector.before_send_span,
    )

    small_model = OpenAIServerModel(
        model_id=small_model_id,
        api_base="https://api.groq.com/openai/v1",
        api_key=groq_api_key,
    )
    large_model = OpenAIServerModel(
        model_id=large_model_id,
        api_base="https://api.groq.com/openai/v1",
        api_key=groq_api_key,
    )

    summaries: list[dict[str, Any]] = []

    # Run 1: ToolCallingAgent with real HTTP PyPI tool
    collector.pop_all()
    sentry_sdk.new_trace()
    tc_agent = ToolCallingAgent(
        tools=[get_pypi_package_info],
        model=small_model,
        name="smoke_tool_calling_agent",
        max_steps=5,
    )
    t0 = time.perf_counter()
    res1 = tc_agent.run(
        "Use get_pypi_package_info to look up the latest version of 'sentry-sdk' on PyPI, "
        "then call final_answer with the package name and version."
    )
    dt1 = time.perf_counter() - t0
    summaries.append(_summarize_run("Run 1: ToolCallingAgent", collector.pop_all(), dt1, res1))

    # Run 2: CodeAgent executing Python code + nested Tool calls
    sentry_sdk.new_trace()
    code_agent = CodeAgent(
        tools=[get_pypi_package_info],
        model=large_model,
        additional_authorized_imports=["json"],
        name="smoke_code_agent",
        max_steps=6,
    )
    t0 = time.perf_counter()
    res2 = code_agent.run(
        "In Python, call get_pypi_package_info for 'smolagents' and 'httpx', parse the JSON results, "
        "and call final_answer with a single sentence showing both latest versions."
    )
    dt2 = time.perf_counter() - t0
    summaries.append(_summarize_run("Run 2: CodeAgent", collector.pop_all(), dt2, res2))

    # Run 3: Two consecutive conversation turns sharing gen_ai.conversation.id
    conv_id = f"smoke-conv-{uuid.uuid4().hex[:12]}"
    conv_model = OpenAIServerModel(
        model_id="qwen/qwen3.8-27b",
        api_base="https://api.groq.com/openai/v1",
        api_key=groq_api_key,
    )
    conv_agent = CodeAgent(
        tools=[get_pypi_package_info],
        model=conv_model,
        additional_authorized_imports=["json"],
        name="smoke_conversation_agent",
        max_steps=5,
    )

    with smolagents_trace_context(
        conversation_id=conv_id,
        metadata={"smoke.turn": 1},
        new_trace=True,
    ):
        t0 = time.perf_counter()
        res3_t1 = conv_agent.run(
            "Use get_pypi_package_info to look up 'pytest', parse its latest_version, remember it along with "
            "the secret codename 'ORION-7', and return both via final_answer."
        )
        dt3_1 = time.perf_counter() - t0
    summaries.append(
        _summarize_run("Run 3 (Turn 1): Conversation", collector.pop_all(), dt3_1, res3_t1)
    )

    with smolagents_trace_context(
        conversation_id=conv_id,
        metadata={"smoke.turn": 2},
        new_trace=True,
    ):
        t0 = time.perf_counter()
        res3_t2 = conv_agent.run(
            "What pytest version and secret codename did we record in Turn 1? Return them concisely via final_answer.",
            reset=False,
        )
        dt3_2 = time.perf_counter() - t0
    summaries.append(
        _summarize_run("Run 3 (Turn 2): Conversation", collector.pop_all(), dt3_2, res3_t2)
    )

    sentry_sdk.flush(timeout=10.0)

    print("\n================ SMOKE TEST SUMMARY ================")
    print(f"Models: small={small_model_id}, large={large_model_id}")
    print(f"Environment={environment}, Release={release}, Shared Conversation ID={conv_id}\n")
    for item in summaries:
        print(f"[{item['label']}]")
        print(f"  trace_id        : {item['trace_id']}")
        print(f"  conversation_id : {item['conversation_id']}")
        print(f"  latency_s       : {item['latency_s']}")
        print(
            f"  tokens          : input={item['input_tokens']}, "
            f"output={item['output_tokens']}, total={item['total_tokens']}"
        )
        print(
            f"  spans           : invoke_agent={item['invoke_spans']}, "
            f"gen_ai.chat={item['chat_spans']} (origins={item['chat_origins']}), "
            f"gen_ai.execute_tool={item['tool_spans']} {item['tool_names']}"
        )
        print(f"  answer          : {item['answer']}\n")


if __name__ == "__main__":
    main()
