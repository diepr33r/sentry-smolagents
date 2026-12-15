"""Unit tests verifying SmolagentsIntegration span tree using Sentry's in-memory transport."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import sentry_sdk
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.completion_usage import CompletionUsage
from sentry_sdk.transport import Transport
from smolagents import CodeAgent, OpenAIServerModel, ToolCallingAgent, tool
from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import TokenUsage

from sentry_smolagents import (
    SmolagentsIntegration,
    set_conversation_id,
    smolagents_trace_context,
)


class InMemoryTransport(Transport):
    """Captures Sentry envelopes in memory without any network I/O."""

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)
        self.envelopes: list[Any] = []

    def capture_envelope(self, envelope: Any) -> None:
        self.envelopes.append(envelope)

    def clear(self) -> None:
        self.envelopes.clear()

    @property
    def spans(self) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for env in self.envelopes:
            for item in env.items:
                if item.type == "span" and item.payload.json:
                    for raw_span in item.payload.json.get("items", []):
                        attrs = {
                            k: (v.get("value") if isinstance(v, dict) and "value" in v else v)
                            for k, v in (raw_span.get("attributes") or {}).items()
                        }
                        collected.append(
                            {
                                "trace_id": raw_span["trace_id"],
                                "span_id": raw_span["span_id"],
                                "parent_span_id": raw_span.get("parent_span_id"),
                                "name": raw_span["name"],
                                "status": raw_span.get("status"),
                                "op": attrs.get("sentry.op"),
                                "attributes": attrs,
                            }
                        )
        return collected

    @property
    def events(self) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for env in self.envelopes:
            for item in env.items:
                if item.type == "event" and item.payload.json:
                    collected.append(item.payload.json)
        return collected


@pytest.fixture
def sentry_transport():
    transport = InMemoryTransport()
    sentry_sdk.init(
        dsn="",
        transport=transport,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[SmolagentsIntegration()],
    )
    sentry_sdk.get_isolation_scope().clear()
    sentry_sdk.get_current_scope().clear()
    sentry_sdk.new_trace()
    yield transport
    sentry_sdk.flush(timeout=5.0)
    transport.clear()


def _make_openai_response(
    *,
    content: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 50,
    completion_tokens: int = 12,
    model: str = "openai/gpt-oss-20b",
    resp_id: str = "chatcmpl-mock-1",
    finish_reason: str = "stop",
) -> ChatCompletion:
    tc_objs = None
    if tool_calls is not None:
        tc_objs = [
            ChatCompletionMessageFunctionToolCall(
                id=tc["id"],
                type="function",
                function=Function(name=tc["name"], arguments=tc["arguments"]),
            )
            for tc in tool_calls
        ]
    return ChatCompletion(
        id=resp_id,
        created=1700000000,
        model=model,
        object="chat.completion",
        choices=[
            Choice(
                finish_reason=finish_reason,  # type: ignore[arg-type]
                index=0,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=content,
                    tool_calls=tc_objs,
                ),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class ScriptedModel(Model):
    """Minimal scripted smolagents Model subclass for unit testing."""

    def __init__(self, responses: list[ChatMessage], model_id: str = "scripted-test-model") -> None:
        super().__init__(model_id=model_id)
        self._responses = list(responses)
        self._idx = 0

    def generate(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Any] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        msg = self._responses[self._idx]
        self._idx += 1
        return msg


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers together.

    Args:
        a: First integer.
        b: Second integer.
    """
    return a + b


def test_tool_calling_agent_span_tree_and_no_double_chat(sentry_transport: InMemoryTransport) -> None:
    model = OpenAIServerModel(
        model_id="openai/gpt-oss-20b",
        api_base="https://api.groq.com/openai/v1",
        api_key="test-key-not-real",
    )
    mock_responses = [
        _make_openai_response(
            content=None,
            tool_calls=[{"id": "call_1", "name": "add_numbers", "arguments": '{"a": 3, "b": 4}'}],
            prompt_tokens=100,
            completion_tokens=20,
            finish_reason="tool_calls",
        ),
        _make_openai_response(
            content=None,
            tool_calls=[{"id": "call_2", "name": "final_answer", "arguments": '{"answer": "7"}'}],
            prompt_tokens=140,
            completion_tokens=15,
            finish_reason="tool_calls",
        ),
    ]

    agent = ToolCallingAgent(
        tools=[add_numbers],
        model=model,
        name="calc_tool_agent",
        max_steps=4,
    )

    assert sentry_sdk.get_client().get_integration("openai") is not None

    with patch.object(model.client.chat.completions, "_post", side_effect=mock_responses):
        result = agent.run("What is 3 + 4?")

    sentry_sdk.flush(timeout=5.0)
    assert str(result) == "7"

    spans = sentry_transport.spans
    invoke_spans = [s for s in spans if s["op"] == "gen_ai.invoke_agent"]
    chat_spans = [s for s in spans if s["op"] == "gen_ai.chat"]
    tool_spans = [s for s in spans if s["op"] == "gen_ai.execute_tool"]

    assert len(invoke_spans) == 1
    assert len(chat_spans) == 2  # No duplicate gen_ai.chat from OpenAIIntegration!
    assert all(s["attributes"].get("sentry.origin") == "auto.ai.smolagents" for s in chat_spans)
    assert len(tool_spans) == 2

    root = invoke_spans[0]
    assert root["name"] == "invoke_agent calc_tool_agent"
    assert root["attributes"]["gen_ai.operation.name"] == "invoke_agent"
    assert root["attributes"]["gen_ai.agent.name"] == "calc_tool_agent"
    assert root["attributes"]["gen_ai.request.model"] == "openai/gpt-oss-20b"
    assert root["attributes"]["gen_ai.provider.name"] == "groq"
    assert root["attributes"]["gen_ai.system"] == "groq"
    assert root["attributes"]["smolagents.agent_type"] == "ToolCallingAgent"
    assert root["attributes"]["smolagents.max_steps"] == 4
    assert root["attributes"]["gen_ai.response.text"] == "7"

    for chat in chat_spans:
        assert chat["parent_span_id"] == root["span_id"]
        assert chat["attributes"]["gen_ai.request.model"] == "openai/gpt-oss-20b"
        assert chat["attributes"]["gen_ai.response.model"] == "openai/gpt-oss-20b"
        assert chat["attributes"]["gen_ai.usage.input_tokens"] > 0
        assert chat["attributes"]["gen_ai.usage.output_tokens"] > 0
        assert chat["attributes"]["gen_ai.usage.total_tokens"] == (
            chat["attributes"]["gen_ai.usage.input_tokens"]
            + chat["attributes"]["gen_ai.usage.output_tokens"]
        )
        assert "gen_ai.request.messages" in chat["attributes"]
        assert "gen_ai.response.text" in chat["attributes"]

    add_span = next(s for s in tool_spans if s["attributes"]["gen_ai.tool.name"] == "add_numbers")
    assert add_span["name"] == "execute_tool add_numbers"
    assert add_span["parent_span_id"] == root["span_id"]
    assert add_span["attributes"]["gen_ai.operation.name"] == "execute_tool"
    assert "Add two integers together." in add_span["attributes"]["gen_ai.tool.description"]
    assert "3" in str(add_span["attributes"]["gen_ai.tool.input"])
    assert str(add_span["attributes"]["gen_ai.tool.output"]) == "7"


def test_code_agent_nested_tool_and_python_interpreter_spans(
    sentry_transport: InMemoryTransport,
) -> None:
    model = ScriptedModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='Thought: compute\n```python\nsq = add_numbers(a=5, b=7)\nfinal_answer(f"sum={sq}")\n```',
                token_usage=TokenUsage(input_tokens=80, output_tokens=25),
            )
        ]
    )
    agent = CodeAgent(tools=[add_numbers], model=model, name="math_code_agent", max_steps=3)
    result = agent.run("Compute 5 + 7 in python")

    sentry_sdk.flush(timeout=5.0)
    assert result == "sum=12"

    spans = sentry_transport.spans
    invoke_spans = [s for s in spans if s["op"] == "gen_ai.invoke_agent"]
    chat_spans = [s for s in spans if s["op"] == "gen_ai.chat"]
    tool_spans = [s for s in spans if s["op"] == "gen_ai.execute_tool"]

    assert len(invoke_spans) == 1
    assert len(chat_spans) == 1
    assert len(tool_spans) >= 2

    root = invoke_spans[0]
    assert root["attributes"]["smolagents.agent_type"] == "CodeAgent"
    assert chat_spans[0]["parent_span_id"] == root["span_id"]
    assert chat_spans[0]["attributes"]["gen_ai.usage.total_tokens"] == 105

    py_span = next(s for s in tool_spans if s["attributes"]["gen_ai.tool.name"] == "python_interpreter")
    assert py_span["name"] == "execute_tool python_interpreter"
    assert py_span["parent_span_id"] == root["span_id"]
    assert "add_numbers" in str(py_span["attributes"]["gen_ai.tool.input"])
    assert "sum=12" in str(py_span["attributes"]["gen_ai.tool.output"])

    nested_add = next(s for s in tool_spans if s["attributes"]["gen_ai.tool.name"] == "add_numbers")
    assert nested_add["parent_span_id"] == py_span["span_id"]
    assert str(nested_add["attributes"]["gen_ai.tool.output"]) == "12"


def test_conversation_id_across_two_turns(sentry_transport: InMemoryTransport) -> None:
    model = ScriptedModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nfinal_answer("turn1-ok")\n```',
                token_usage=TokenUsage(input_tokens=40, output_tokens=10),
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nfinal_answer("turn2-ok")\n```',
                token_usage=TokenUsage(input_tokens=60, output_tokens=12),
            ),
        ]
    )
    agent = CodeAgent(tools=[], model=model, name="conv_agent", max_steps=2)

    conv_id = "conv-smoke-unit-001"
    with smolagents_trace_context(
        conversation_id=conv_id,
        metadata={"app.turn": 1},
        new_trace=True,
    ):
        r1 = agent.run("Turn 1")

    with smolagents_trace_context(
        conversation_id=conv_id,
        metadata={"app.turn": 2},
        new_trace=True,
    ):
        r2 = agent.run("Turn 2", reset=False)

    set_conversation_id(None)
    sentry_sdk.flush(timeout=5.0)
    assert r1 == "turn1-ok"
    assert r2 == "turn2-ok"

    invoke_spans = [s for s in sentry_transport.spans if s["op"] == "gen_ai.invoke_agent"]
    assert len(invoke_spans) == 2
    assert invoke_spans[0]["trace_id"] != invoke_spans[1]["trace_id"]

    gen_ai_spans = [s for s in sentry_transport.spans if str(s["op"]).startswith("gen_ai.")]
    assert len(gen_ai_spans) >= 4
    for sp in gen_ai_spans:
        assert sp["attributes"].get("gen_ai.conversation.id") == conv_id


def test_tool_error_marks_span_error_and_preserves_retry_loop(
    sentry_transport: InMemoryTransport,
) -> None:
    attempts = {"count": 0}

    @tool
    def flaky_lookup(key: str) -> str:
        """Fail on the first call and succeed on the second call.

        Args:
            key: Lookup key.
        """
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ValueError("Transient failure on first attempt")
        return f"value-for-{key}"

    model = ScriptedModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nres = flaky_lookup("alpha")\nfinal_answer(res)\n```',
                token_usage=TokenUsage(input_tokens=50, output_tokens=15),
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nres = flaky_lookup("alpha")\nfinal_answer(res)\n```',
                token_usage=TokenUsage(input_tokens=90, output_tokens=15),
            ),
        ]
    )

    agent = CodeAgent(tools=[flaky_lookup], model=model, name="retry_agent", max_steps=3)
    result = agent.run("Lookup alpha")

    sentry_sdk.flush(timeout=5.0)
    assert result == "value-for-alpha"
    assert attempts["count"] == 2

    flaky_spans = [
        s
        for s in sentry_transport.spans
        if s["op"] == "gen_ai.execute_tool" and s["attributes"].get("gen_ai.tool.name") == "flaky_lookup"
    ]
    assert len(flaky_spans) == 2
    assert flaky_spans[0]["status"] == "error"
    assert flaky_spans[0]["attributes"].get("error.type") == "ValueError"
    assert flaky_spans[1]["status"] == "ok"
    assert flaky_spans[1]["attributes"].get("gen_ai.tool.output") == "value-for-alpha"

    py_spans = [
        s
        for s in sentry_transport.spans
        if s["op"] == "gen_ai.execute_tool" and s["attributes"].get("gen_ai.tool.name") == "python_interpreter"
    ]
    assert len(py_spans) == 2
    assert py_spans[0]["status"] == "error"
    assert py_spans[1]["status"] == "ok"

    assert len(sentry_transport.events) >= 1


def test_data_collection_disabled_omits_messages_and_tool_io() -> None:
    transport = InMemoryTransport()
    sentry_sdk.init(
        dsn="",
        transport=transport,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": False, "outputs": False}},
        integrations=[SmolagentsIntegration()],
    )
    sentry_sdk.new_trace()

    model = ScriptedModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content='```python\nv = add_numbers(a=2, b=3)\nfinal_answer(str(v))\n```',
                token_usage=TokenUsage(input_tokens=30, output_tokens=10),
            )
        ]
    )
    agent = CodeAgent(tools=[add_numbers], model=model, name="private_agent", max_steps=2)
    result = agent.run("Add 2 and 3")
    sentry_sdk.flush(timeout=5.0)

    assert result == "5"
    spans = transport.spans
    chat_span = next(s for s in spans if s["op"] == "gen_ai.chat")
    assert chat_span["attributes"]["gen_ai.usage.total_tokens"] == 40
    assert "gen_ai.request.messages" not in chat_span["attributes"]
    assert "gen_ai.response.text" not in chat_span["attributes"]

    tool_span = next(
        s for s in spans if s["op"] == "gen_ai.execute_tool" and s["attributes"].get("gen_ai.tool.name") == "add_numbers"
    )
    assert "gen_ai.tool.input" not in tool_span["attributes"]
    assert "gen_ai.tool.output" not in tool_span["attributes"]

    # Also verify privacy-by-default fallback when neither data_collection nor send_default_pii is configured
    from sentry_smolagents.integration import _should_collect_ai_data

    with patch.object(sentry_sdk.get_client(), "options", {}):
        assert _should_collect_ai_data("inputs") is False
        assert _should_collect_ai_data("outputs") is False


def test_standalone_openai_still_traced_and_tool_calling_retry(
    sentry_transport: InMemoryTransport,
) -> None:
    model = OpenAIServerModel(
        model_id="openai/gpt-oss-20b",
        api_base="https://api.groq.com/openai/v1",
        api_key="test-key-not-real",
    )
    standalone_resp = _make_openai_response(content="pong", prompt_tokens=10, completion_tokens=2)
    with patch.object(model.client.chat.completions, "_post", return_value=standalone_resp):
        model.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "ping"}],
        )

    sentry_sdk.flush(timeout=5.0)
    standalone_chats = [s for s in sentry_transport.spans if s["op"] == "gen_ai.chat"]
    assert len(standalone_chats) == 1
    assert standalone_chats[0]["attributes"].get("sentry.origin") == "auto.ai.openai"

    sentry_transport.clear()
    sentry_sdk.new_trace()

    calls = {"n": 0}

    @tool
    def flaky_tc_tool(item: str) -> str:
        """Fail once then succeed for ToolCallingAgent.

        Args:
            item: Item name.
        """
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom-once")
        return f"ok:{item}"

    tc_responses = [
        _make_openai_response(
            content=None,
            tool_calls=[{"id": "c1", "name": "flaky_tc_tool", "arguments": '{"item": "pkg"}'}],
            finish_reason="tool_calls",
        ),
        _make_openai_response(
            content=None,
            tool_calls=[{"id": "c2", "name": "flaky_tc_tool", "arguments": '{"item": "pkg"}'}],
            finish_reason="tool_calls",
        ),
        _make_openai_response(
            content=None,
            tool_calls=[{"id": "c3", "name": "final_answer", "arguments": '{"answer": "ok:pkg"}'}],
            finish_reason="tool_calls",
        ),
    ]
    agent = ToolCallingAgent(tools=[flaky_tc_tool], model=model, name="tc_retry_agent", max_steps=4)
    with patch.object(model.client.chat.completions, "_post", side_effect=tc_responses):
        res = agent.run("Fetch pkg")

    sentry_sdk.flush(timeout=5.0)
    assert str(res) == "ok:pkg"

    flaky_spans = [
        s
        for s in sentry_transport.spans
        if s["op"] == "gen_ai.execute_tool" and s["attributes"].get("gen_ai.tool.name") == "flaky_tc_tool"
    ]
    assert len(flaky_spans) == 2
    assert flaky_spans[0]["status"] == "error"
    assert flaky_spans[1]["status"] == "ok"
    assert len([s for s in sentry_transport.spans if s["op"] == "gen_ai.chat"]) == 3

