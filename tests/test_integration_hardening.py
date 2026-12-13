"""Hardening unit tests for SmolagentsIntegration (SDK 3.1.0 lifecycle, multi-turn metrics, streaming)."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import pytest
import sentry_sdk
from smolagents import CodeAgent, tool
from smolagents.models import ChatMessage, ChatMessageStreamDelta, MessageRole, Model
from smolagents.monitoring import TokenUsage

from sentry_smolagents import SmolagentsIntegration, smolagents_trace_context
from test_smoke_spans import InMemoryTransport, ScriptedModel, add_numbers


@pytest.fixture
def transport():
    mem = InMemoryTransport()
    sentry_sdk.init(
        dsn="",
        transport=mem,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[SmolagentsIntegration()],
    )
    sentry_sdk.get_isolation_scope().clear()
    sentry_sdk.get_current_scope().clear()
    sentry_sdk.new_trace()
    yield mem
    sentry_sdk.flush(timeout=5.0)
    mem.clear()


class StreamingScriptedModel(Model):
    """Scripted model supporting generate_stream for streaming lifecycle tests."""

    def __init__(self, chunks_per_call: list[list[ChatMessageStreamDelta]]) -> None:
        super().__init__(model_id="streaming-scripted-model")
        self._calls = list(chunks_per_call)
        self._idx = 0

    def generate(self, messages: list[Any], **kwargs: Any) -> ChatMessage:
        raise NotImplementedError("Use generate_stream")

    def generate_stream(self, messages: list[Any], **kwargs: Any) -> Generator[ChatMessageStreamDelta, None, None]:
        chunks = self._calls[self._idx]
        self._idx += 1
        for chunk in chunks:
            yield chunk


def test_multiturn_step_counters_and_conversation_attributes(transport: InMemoryTransport) -> None:
    model = ScriptedModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nx = add_numbers(a=10, b=5)\nprint(x)\n```',
                token_usage=TokenUsage(input_tokens=50, output_tokens=20),
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nfinal_answer(f"val={x}")\n```',
                token_usage=TokenUsage(input_tokens=80, output_tokens=15),
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nfinal_answer(f"recalled={x}")\n```',
                token_usage=TokenUsage(input_tokens=110, output_tokens=12),
            ),
        ]
    )
    agent = CodeAgent(tools=[add_numbers], model=model, name="turn_metrics_agent", max_steps=4)

    with smolagents_trace_context(conversation_id="conv-hardening-1", new_trace=True):
        out1 = agent.run("Turn 1 task: add 10 and 5")

    assert sentry_sdk.get_current_span() is None  # No active span leak!

    with smolagents_trace_context(conversation_id="conv-hardening-1", new_trace=True):
        out2 = agent.run("Turn 2 task: recall x", reset=False)

    assert sentry_sdk.get_current_span() is None
    sentry_sdk.flush(timeout=5.0)

    assert out1 == "val=15"
    assert out2 == "recalled=15"

    invokes = [s for s in transport.spans if s["op"] == "gen_ai.invoke_agent"]
    assert len(invokes) == 2

    t1, t2 = invokes[0]["attributes"], invokes[1]["attributes"]
    assert t1["gen_ai.user.message"] == "Turn 1 task: add 10 and 5"
    assert t2["gen_ai.user.message"] == "Turn 2 task: recall x"
    assert "gen_ai.input.messages" in t1
    assert "gen_ai.input.messages" in t2

    # Turn 1 ran 2 steps; Turn 2 ran 1 new step (total memory steps = 3)
    assert t1["smolagents.turn_steps"] == 2
    assert t1["smolagents.memory_steps_total"] == 2
    assert t2["smolagents.turn_steps"] == 1
    assert t2["smolagents.memory_steps_total"] == 3

    # Per-turn aggregated metrics live strictly under smolagents.* (never gen_ai.usage.* on invoke_agent!)
    assert "gen_ai.usage.input_tokens" not in t1
    assert "gen_ai.usage.total_tokens" not in t1
    assert t1["smolagents.chat_calls_count"] == 2
    assert t1["smolagents.total_input_tokens"] == 130
    assert t1["smolagents.total_output_tokens"] == 35
    assert t1["smolagents.total_tokens"] == 165
    assert t2["smolagents.chat_calls_count"] == 1
    assert t2["smolagents.total_input_tokens"] == 110
    assert t2["smolagents.total_output_tokens"] == 12
    assert t2["smolagents.total_tokens"] == 122


def test_error_counters_and_no_active_span_leak_on_crash(transport: InMemoryTransport) -> None:
    @tool
    def always_boom(msg: str) -> str:
        """Always raise an error.

        Args:
            msg: Error message.
        """
        raise ValueError(msg)

    model = ScriptedModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nalways_boom("fail-step-1")\n```',
                token_usage=TokenUsage(input_tokens=40, output_tokens=10),
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nfinal_answer("recovered")\n```',
                token_usage=TokenUsage(input_tokens=70, output_tokens=10),
            ),
        ]
    )
    agent = CodeAgent(tools=[always_boom], model=model, name="err_counter_agent", max_steps=3)
    res = agent.run("Trigger tool error then recover")
    assert res == "recovered"
    assert sentry_sdk.get_current_span() is None

    # Now verify unhandled model crash also leaves zero leaked active spans
    class CrashingModel(Model):
        def __init__(self) -> None:
            super().__init__(model_id="crash-model")

        def generate(self, messages: list[Any], **kwargs: Any) -> ChatMessage:
            raise RuntimeError("API unavailable")

    bad_agent = CodeAgent(tools=[], model=CrashingModel(), name="crash_agent", max_steps=2)
    with pytest.raises(Exception):
        bad_agent.run("Will crash")

    assert sentry_sdk.get_current_span() is None
    assert not sentry_sdk.get_current_scope()._agent_framework_chat_generation_entered

    sentry_sdk.flush(timeout=5.0)
    invokes = {s["attributes"]["gen_ai.agent.name"]: s for s in transport.spans if s["op"] == "gen_ai.invoke_agent"}

    err_attrs = invokes["err_counter_agent"]["attributes"]
    assert err_attrs["smolagents.tool_error_count"] == 1
    assert err_attrs["smolagents.interpreter_error_count"] == 1
    assert err_attrs["smolagents.tool_calls_count"] >= 3

    crash_span = invokes["crash_agent"]
    assert crash_span["status"] == "error"
    assert crash_span["attributes"]["smolagents.chat_calls_count"] == 1


def test_streaming_run_and_early_generator_close_no_span_leak(transport: InMemoryTransport) -> None:
    model = StreamingScriptedModel(
        chunks_per_call=[
            [
                ChatMessageStreamDelta(content="```python\n"),
                ChatMessageStreamDelta(content='final_answer("stream-ok")\n```'),
                ChatMessageStreamDelta(content="", token_usage=TokenUsage(input_tokens=42, output_tokens=11)),
            ]
        ]
    )
    agent = CodeAgent(tools=[], model=model, name="stream_agent", stream_outputs=True, max_steps=2)

    stream_gen = agent.run("Run streaming", stream=True)
    items = list(stream_gen)
    assert len(items) > 0
    assert sentry_sdk.get_current_span() is None
    assert not sentry_sdk.get_current_scope()._agent_framework_chat_generation_entered

    # Early generator close should also cleanly finish the span without marking it error
    model2 = StreamingScriptedModel(
        chunks_per_call=[
            [
                ChatMessageStreamDelta(content="```python\n"),
                ChatMessageStreamDelta(content='final_answer("never-finished")\n```'),
                ChatMessageStreamDelta(content="", token_usage=TokenUsage(input_tokens=20, output_tokens=5)),
            ]
        ]
    )
    agent2 = CodeAgent(tools=[], model=model2, name="early_close_agent", stream_outputs=True, max_steps=2)
    gen2 = agent2.run("Early close", stream=True)
    first_item = next(gen2)
    assert first_item is not None
    gen2.close()
    assert sentry_sdk.get_current_span() is None

    sentry_sdk.flush(timeout=5.0)
    invokes = {s["attributes"]["gen_ai.agent.name"]: s for s in transport.spans if s["op"] == "gen_ai.invoke_agent"}
    assert invokes["stream_agent"]["attributes"]["smolagents.total_tokens"] == 53
    assert invokes["stream_agent"]["attributes"]["gen_ai.response.text"] == "stream-ok"
    assert invokes["early_close_agent"]["status"] == "ok"
