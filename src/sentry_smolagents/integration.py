"""Sentry AI Agent Tracing integration for HuggingFace smolagents."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Iterator, Optional

import sentry_sdk
from sentry_sdk.ai.utils import normalize_message_role, normalize_message_roles, set_data_normalized
from sentry_sdk.consts import OP, SPANDATA
from sentry_sdk.integrations import DidNotEnable, Integration
from sentry_sdk.traces import Span, SpanStatus, _AgentFrameworkChatGenerationContext
from sentry_sdk.utils import capture_internal_exceptions, event_from_exception, reraise, safe_serialize

try:
    import smolagents
    from smolagents.agents import FinalAnswerStep, MultiStepAgent, RunResult, ToolCallingAgent
    from smolagents.local_python_executor import LocalPythonExecutor
    from smolagents.memory import ActionStep, PlanningStep
    from smolagents.models import Model, agglomerate_stream_deltas, get_tool_json_schema
    from smolagents.tools import PipelineTool, Tool
except ImportError as exc:
    raise DidNotEnable("smolagents is not installed or incompatible") from exc

try:
    from smolagents.remote_executors import RemotePythonExecutor
except ImportError:
    RemotePythonExecutor = None  # type: ignore[misc,assignment]


@dataclass
class _RunMetrics:
    """Thread-safe per-turn counters attached to the invoke_agent span under smolagents.*."""

    tool_calls_count: int = 0
    tool_error_count: int = 0
    interpreter_error_count: int = 0
    chat_calls_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def inc_tool_calls(self) -> None:
        with self._lock:
            self.tool_calls_count += 1

    def inc_tool_errors(self) -> None:
        with self._lock:
            self.tool_error_count += 1

    def inc_interpreter_errors(self) -> None:
        with self._lock:
            self.interpreter_error_count += 1

    def inc_chat_calls(self) -> None:
        with self._lock:
            self.chat_calls_count += 1

    def add_tokens(
        self,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        total_tokens: Optional[int],
    ) -> None:
        with self._lock:
            in_tok = input_tokens if isinstance(input_tokens, int) else 0
            out_tok = output_tokens if isinstance(output_tokens, int) else 0
            tot_tok = total_tokens if isinstance(total_tokens, int) else (in_tok + out_tok)
            self.total_input_tokens += in_tok
            self.total_output_tokens += out_tok
            self.total_tokens += tot_tok


_CONVERSATION_ID_VAR: ContextVar[Optional[str]] = ContextVar(
    "sentry_smolagents_conversation_id", default=None
)
_AGENT_NAME_OVERRIDE_VAR: ContextVar[Optional[str]] = ContextVar(
    "sentry_smolagents_agent_name_override", default=None
)
_ACTIVE_AGENT_NAME_VAR: ContextVar[Optional[str]] = ContextVar(
    "sentry_smolagents_active_agent_name", default=None
)
_ACTIVE_PROVIDER_VAR: ContextVar[Optional[str]] = ContextVar(
    "sentry_smolagents_active_provider", default=None
)
_METADATA_VAR: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "sentry_smolagents_metadata", default=None
)
_RUN_METRICS_VAR: ContextVar[Optional[_RunMetrics]] = ContextVar(
    "sentry_smolagents_run_metrics", default=None
)
_IN_MODEL_GENERATE_VAR: ContextVar[bool] = ContextVar(
    "sentry_smolagents_in_model_generate", default=False
)
_SKIP_TOOL_ID_VAR: ContextVar[Optional[int]] = ContextVar(
    "sentry_smolagents_skip_tool_id", default=None
)

# Segment-indexed registries allow child spans executed in worker threads (such as
# LocalPythonExecutor's Windows timeout thread, where ThreadingIntegration propagates
# Sentry's Scope/Span but not custom ContextVars) to update the enclosing run's metrics.
_REGISTRY_LOCK = threading.Lock()
_RUN_METRICS_BY_SEGMENT: dict[str, _RunMetrics] = {}
_AGENT_NAME_BY_SEGMENT: dict[str, str] = {}
_PROVIDER_BY_SEGMENT: dict[str, str] = {}


def _current_segment_id() -> Optional[str]:
    cur = sentry_sdk.get_current_span()
    if cur is None:
        return None
    segment = getattr(cur, "_segment", None) or cur
    return getattr(segment, "span_id", None)


def _get_active_run_metrics() -> Optional[_RunMetrics]:
    metrics = _RUN_METRICS_VAR.get()
    if metrics is not None:
        return metrics
    seg_id = _current_segment_id()
    if seg_id:
        with _REGISTRY_LOCK:
            return _RUN_METRICS_BY_SEGMENT.get(seg_id)
    return None


def _get_active_agent_name() -> Optional[str]:
    name = _ACTIVE_AGENT_NAME_VAR.get()
    if name:
        return name
    seg_id = _current_segment_id()
    if seg_id:
        with _REGISTRY_LOCK:
            return _AGENT_NAME_BY_SEGMENT.get(seg_id)
    return None


def _get_active_provider() -> Optional[str]:
    prov = _ACTIVE_PROVIDER_VAR.get()
    if prov:
        return prov
    seg_id = _current_segment_id()
    if seg_id:
        with _REGISTRY_LOCK:
            return _PROVIDER_BY_SEGMENT.get(seg_id)
    return None


def _register_segment_state(span: Span, *, agent_name: str, provider: str, metrics: _RunMetrics) -> Optional[str]:
    seg_id = getattr(span, "span_id", None)
    if seg_id:
        with _REGISTRY_LOCK:
            _RUN_METRICS_BY_SEGMENT[seg_id] = metrics
            _AGENT_NAME_BY_SEGMENT[seg_id] = agent_name
            _PROVIDER_BY_SEGMENT[seg_id] = provider
    return seg_id


def _unregister_segment_state(seg_id: Optional[str]) -> None:
    if seg_id:
        with _REGISTRY_LOCK:
            _RUN_METRICS_BY_SEGMENT.pop(seg_id, None)
            _AGENT_NAME_BY_SEGMENT.pop(seg_id, None)
            _PROVIDER_BY_SEGMENT.pop(seg_id, None)

_WRAPPED_ATTR = "_sentry_smolagents_wrapped"

_PROVIDER_URL_HINTS: tuple[tuple[str, str], ...] = (
    ("groq.com", "groq"),
    ("together.xyz", "together"),
    ("fireworks.ai", "fireworks"),
    ("openrouter.ai", "openrouter"),
    ("huggingface.co", "huggingface"),
    ("anthropic.com", "anthropic"),
    ("generativelanguage.googleapis.com", "google"),
)


def set_conversation_id(conversation_id: Optional[str]) -> None:
    """Bind or clear a GenAI conversation ID on the current Sentry scope and smolagents context."""
    _CONVERSATION_ID_VAR.set(conversation_id)
    scope = sentry_sdk.get_current_scope()
    if conversation_id:
        scope.set_conversation_id(conversation_id)
    else:
        scope.remove_conversation_id()


def get_conversation_id() -> Optional[str]:
    """Return the active conversation ID from context or Sentry scopes."""
    conv_id = _CONVERSATION_ID_VAR.get()
    if conv_id:
        return conv_id
    current_id = sentry_sdk.get_current_scope().get_conversation_id()
    if current_id:
        return current_id
    return sentry_sdk.get_isolation_scope().get_conversation_id()


@contextmanager
def smolagents_trace_context(
    conversation_id: Optional[str] = None,
    *,
    agent_name: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    new_trace: bool = False,
) -> Iterator[sentry_sdk.Scope]:
    """Context manager attaching conversation ID, agent override, and custom metadata to smolagents traces."""
    if new_trace:
        sentry_sdk.new_trace()

    with sentry_sdk.new_scope() as scope:
        conv_token = _CONVERSATION_ID_VAR.set(
            conversation_id if conversation_id is not None else _CONVERSATION_ID_VAR.get()
        )
        name_token = _AGENT_NAME_OVERRIDE_VAR.set(
            agent_name if agent_name is not None else _AGENT_NAME_OVERRIDE_VAR.get()
        )
        merged_meta = dict(_METADATA_VAR.get() or {})
        if metadata:
            merged_meta.update(metadata)
        meta_token = _METADATA_VAR.set(merged_meta or None)

        if conversation_id:
            scope.set_conversation_id(conversation_id)

        try:
            yield scope
        finally:
            with capture_internal_exceptions():
                _METADATA_VAR.reset(meta_token)
            with capture_internal_exceptions():
                _AGENT_NAME_OVERRIDE_VAR.reset(name_token)
            with capture_internal_exceptions():
                _CONVERSATION_ID_VAR.reset(conv_token)


def _should_collect_ai_data(kind: str) -> bool:
    """Check whether GenAI inputs/outputs should be captured per Sentry SDK configuration."""
    client = sentry_sdk.get_client()
    options = getattr(client, "options", None) or {}
    data_collection = options.get("data_collection")
    if isinstance(data_collection, dict):
        gen_ai = data_collection.get("gen_ai")
        if isinstance(gen_ai, dict) and kind in gen_ai:
            return bool(gen_ai[kind])
    if options.get("send_default_pii") is not None:
        return bool(options["send_default_pii"])
    return False


def _get_model_id(model: Any) -> Optional[str]:
    if model is None:
        return None
    for attr in ("model_id", "model", "model_name"):
        val = getattr(model, attr, None)
        if val:
            return str(val)
    return None


def _infer_provider(model: Any) -> str:
    if model is None:
        return "smolagents"

    base_url = ""
    client_kwargs = getattr(model, "client_kwargs", None)
    if isinstance(client_kwargs, Mapping) and client_kwargs.get("base_url"):
        base_url = str(client_kwargs["base_url"])
    elif getattr(model, "api_base", None):
        base_url = str(getattr(model, "api_base"))
    else:
        client = getattr(model, "client", None)
        if client is not None and getattr(client, "base_url", None):
            base_url = str(client.base_url)

    lowered_url = base_url.lower()
    for needle, provider_name in _PROVIDER_URL_HINTS:
        if needle in lowered_url:
            return provider_name

    cls_name = type(model).__name__
    if "AzureOpenAI" in cls_name:
        return "azure.openai"
    if "OpenAI" in cls_name:
        return "openai"
    if "InferenceClient" in cls_name:
        return "huggingface"
    if "Bedrock" in cls_name:
        return "aws.bedrock"
    if "LiteLLM" in cls_name:
        model_id = _get_model_id(model) or ""
        if "/" in model_id:
            return model_id.split("/", 1)[0]
        return "litellm"
    if cls_name in ("TransformersModel", "VLLMModel", "MLXModel"):
        return "local"
    return "smolagents"


def _apply_common_context_attributes(span: Span, *, include_conversation: bool = True) -> None:
    if include_conversation:
        conv_id = get_conversation_id()
        if conv_id:
            span.set_attribute(SPANDATA.GEN_AI_CONVERSATION_ID, conv_id)

    agent_name = _get_active_agent_name()
    if agent_name and SPANDATA.GEN_AI_AGENT_NAME not in span.get_attributes():
        span.set_attribute(SPANDATA.GEN_AI_AGENT_NAME, agent_name)


def _mark_span_error(span: Span, exc: BaseException, *, handled: bool) -> None:
    with capture_internal_exceptions():
        span.status = SpanStatus.ERROR.value
        span.set_attribute("error.type", type(exc).__name__)
        event, hint = event_from_exception(
            exc,
            mechanism={"type": "smolagents", "handled": handled},
        )
        sentry_sdk.capture_event(event, hint=hint)


def _normalize_role(role: Any) -> str:
    raw_role = getattr(role, "value", role)
    role_str = str(raw_role) if raw_role is not None else "user"
    if role_str == "tool-call":
        return "assistant"
    if role_str == "tool-response":
        return "tool"
    return normalize_message_role(role_str)


def _serialize_tool_calls_list(tool_calls: Any) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls or ():
        fn = getattr(tc, "function", None)
        if fn is not None:
            serialized.append(
                {
                    "id": getattr(tc, "id", None),
                    "type": getattr(tc, "type", "function"),
                    "name": getattr(fn, "name", None),
                    "arguments": getattr(fn, "arguments", None),
                }
            )
        elif isinstance(tc, Mapping):
            serialized.append(dict(tc))
        else:
            serialized.append({"raw": safe_serialize(tc)})
    return serialized


def _normalize_smolagents_messages(
    messages: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Normalize smolagents ChatMessage/dict lists for Sentry gen_ai attributes."""
    if not messages:
        return [], []
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}], []

    normalized: list[dict[str, Any]] = []
    system_parts: list[dict[str, str]] = []

    for msg in messages:
        if isinstance(msg, Mapping):
            role = _normalize_role(msg.get("role", "user"))
            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
        else:
            role = _normalize_role(getattr(msg, "role", "user"))
            content = getattr(msg, "content", None)
            tool_calls = getattr(msg, "tool_calls", None)

        entry: dict[str, Any] = {"role": role}
        if content is not None:
            entry["content"] = content
        if tool_calls:
            entry["tool_calls"] = _serialize_tool_calls_list(tool_calls)
        normalized.append(entry)

        if role == "system" and content is not None:
            text_val = content if isinstance(content, str) else safe_serialize(content)
            system_parts.append({"type": "text", "content": text_val})

    return normalize_message_roles(normalized), system_parts


def _to_otel_input_messages(normalized_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert normalized messages into Sentry/OTel gen_ai.input.messages parts schema."""
    otel_msgs: list[dict[str, Any]] = []
    for msg in normalized_messages:
        role = msg.get("role", "user")
        parts: list[dict[str, Any]] = []
        content = msg.get("content")
        if isinstance(content, str):
            parts.append({"type": "text", "content": content})
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, Mapping) and item.get("type") == "text":
                    parts.append({"type": "text", "content": str(item.get("text", item.get("content", "")))})
                else:
                    parts.append({"type": "text", "content": safe_serialize(item)})
        elif content is not None:
            parts.append({"type": "text", "content": safe_serialize(content)})

        for tc in msg.get("tool_calls") or ():
            parts.append(
                {
                    "type": "tool_call",
                    "id": tc.get("id"),
                    "name": tc.get("name"),
                    "arguments": tc.get("arguments"),
                }
            )
        if parts:
            otel_msgs.append({"role": role, "parts": parts})
    return otel_msgs


def _set_available_tools_attributes(span: Span, tools: Any) -> None:
    if not tools:
        return
    tool_list = list(tools.values()) if isinstance(tools, Mapping) else list(tools)
    available: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []

    for tool_obj in tool_list:
        name = getattr(tool_obj, "name", None)
        if not name:
            continue
        desc = getattr(tool_obj, "description", None) or ""
        available.append({"name": name, "description": desc})
        try:
            definitions.append(get_tool_json_schema(tool_obj))
        except Exception:
            definitions.append({"type": "function", "name": name, "description": desc})

    if available:
        set_data_normalized(span, SPANDATA.GEN_AI_REQUEST_AVAILABLE_TOOLS, available, unpack=False)
    if definitions:
        span.set_attribute(SPANDATA.GEN_AI_TOOL_DEFINITIONS, safe_serialize(definitions))


def _format_tool_input(tool: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if kwargs and not args:
        return kwargs
    if len(args) == 1 and not kwargs and isinstance(args[0], Mapping):
        return dict(args[0])
    if args:
        inputs_schema = getattr(tool, "inputs", None)
        if isinstance(inputs_schema, Mapping) and len(args) <= len(inputs_schema):
            mapped = dict(zip(inputs_schema.keys(), args))
            mapped.update(kwargs)
            return mapped
        if kwargs:
            return {"args": list(args), "kwargs": kwargs}
        return args[0] if len(args) == 1 else list(args)
    return {}


def _set_tool_input_attribute(span: Span, value: Any) -> None:
    if not _should_collect_ai_data("inputs"):
        return
    serialized = value if isinstance(value, str) else safe_serialize(value)
    span.set_attribute(SPANDATA.GEN_AI_TOOL_INPUT, serialized)
    span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS, serialized)


def _set_tool_output_attribute(span: Span, value: Any) -> None:
    if not _should_collect_ai_data("outputs") or value is None:
        return
    serialized = value if isinstance(value, str) else safe_serialize(value)
    span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, serialized)
    span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, serialized)


def _build_tool_span_attributes(
    tool_name: str,
    tool_description: Optional[str],
) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
        "sentry.origin": SmolagentsIntegration.origin,
        SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
        SPANDATA.GEN_AI_TOOL_NAME: tool_name,
    }
    if tool_description is not None:
        attrs[SPANDATA.GEN_AI_TOOL_DESCRIPTION] = tool_description
    return attrs


def _set_model_request_attributes(
    span: Span,
    model: Any,
    messages: Any,
    tools_to_call_from: Any,
    kwargs: Mapping[str, Any],
) -> None:
    model_kwargs = getattr(model, "kwargs", None)
    merged_params: dict[str, Any] = {}
    if isinstance(model_kwargs, Mapping):
        merged_params.update(model_kwargs)
    merged_params.update(kwargs)

    param_map = (
        ("temperature", SPANDATA.GEN_AI_REQUEST_TEMPERATURE),
        ("max_tokens", SPANDATA.GEN_AI_REQUEST_MAX_TOKENS),
        ("top_p", SPANDATA.GEN_AI_REQUEST_TOP_P),
        ("frequency_penalty", SPANDATA.GEN_AI_REQUEST_FREQUENCY_PENALTY),
        ("presence_penalty", SPANDATA.GEN_AI_REQUEST_PRESENCE_PENALTY),
        ("seed", SPANDATA.GEN_AI_REQUEST_SEED),
    )
    for param_name, spandata_key in param_map:
        val = merged_params.get(param_name)
        if val is not None:
            span.set_attribute(spandata_key, val)

    if not _should_collect_ai_data("inputs"):
        return

    normalized_messages, system_parts = _normalize_smolagents_messages(messages)
    if system_parts:
        span.set_attribute(SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS, json.dumps(system_parts))
    if normalized_messages:
        set_data_normalized(span, SPANDATA.GEN_AI_REQUEST_MESSAGES, normalized_messages, unpack=False)
        otel_input = _to_otel_input_messages(normalized_messages)
        if otel_input:
            span.set_attribute(SPANDATA.GEN_AI_INPUT_MESSAGES, safe_serialize(otel_input))

    if tools_to_call_from:
        _set_available_tools_attributes(span, tools_to_call_from)


def _set_model_response_attributes(span: Span, chat_message: Any, fallback_model_id: str) -> None:
    if chat_message is None:
        return

    raw = getattr(chat_message, "raw", None)
    response_model = getattr(raw, "model", None) or fallback_model_id
    if response_model:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_MODEL, str(response_model))

    response_id = getattr(raw, "id", None)
    if response_id:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_ID, str(response_id))

    choices = getattr(raw, "choices", None)
    if choices:
        finish_reasons = [
            str(choice.finish_reason)
            for choice in choices
            if getattr(choice, "finish_reason", None) is not None
        ]
        if finish_reasons:
            set_data_normalized(span, SPANDATA.GEN_AI_RESPONSE_FINISH_REASONS, finish_reasons)

    _set_token_usage_attributes(span, getattr(chat_message, "token_usage", None), raw)

    if not _should_collect_ai_data("outputs"):
        return

    tool_calls = getattr(chat_message, "tool_calls", None)
    serialized_tool_calls = _serialize_tool_calls_list(tool_calls) if tool_calls else []
    if serialized_tool_calls:
        set_data_normalized(span, SPANDATA.GEN_AI_RESPONSE_TOOL_CALLS, serialized_tool_calls, unpack=False)

    content = getattr(chat_message, "content", None)
    if content is not None:
        response_text: Any = content
    elif serialized_tool_calls:
        response_text = safe_serialize(serialized_tool_calls)
    else:
        response_text = ""

    set_data_normalized(span, SPANDATA.GEN_AI_RESPONSE_TEXT, response_text, unpack=False)

    parts: list[dict[str, Any]] = []
    if content:
        parts.append({"type": "text", "content": content if isinstance(content, str) else safe_serialize(content)})
    for tc in serialized_tool_calls:
        parts.append({"type": "tool_call", "name": tc.get("name"), "arguments": safe_serialize(tc.get("arguments"))})
    if parts:
        span.set_attribute(
            SPANDATA.GEN_AI_OUTPUT_MESSAGES,
            json.dumps([{"role": getattr(getattr(chat_message, "role", None), "value", "assistant"), "parts": parts}]),
        )


def _set_token_usage_attributes(span: Span, token_usage: Any, raw: Any) -> None:
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

    if token_usage is not None:
        input_tokens = getattr(token_usage, "input_tokens", None)
        output_tokens = getattr(token_usage, "output_tokens", None)
        total_tokens = getattr(token_usage, "total_tokens", None)

    raw_usage = getattr(raw, "usage", None)
    if raw_usage is not None:
        if input_tokens is None:
            input_tokens = getattr(raw_usage, "prompt_tokens", None)
        if output_tokens is None:
            output_tokens = getattr(raw_usage, "completion_tokens", None)
        if total_tokens is None:
            total_tokens = getattr(raw_usage, "total_tokens", None)

        prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
        cached = getattr(prompt_details, "cached_tokens", None) if prompt_details is not None else None
        if isinstance(cached, int) and cached > 0:
            span.set_attribute(SPANDATA.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cached)

        completion_details = getattr(raw_usage, "completion_tokens_details", None)
        reasoning = getattr(completion_details, "reasoning_tokens", None) if completion_details is not None else None
        if isinstance(reasoning, int) and reasoning > 0:
            span.set_attribute(SPANDATA.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, reasoning)

    computed_total: Optional[int] = total_tokens
    if isinstance(input_tokens, int):
        span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    if isinstance(output_tokens, int):
        span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens)
    if isinstance(total_tokens, int):
        span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, total_tokens)
    elif isinstance(input_tokens, int) and isinstance(output_tokens, int):
        computed_total = input_tokens + output_tokens
        span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, computed_total)

    metrics = _get_active_run_metrics()
    if metrics is not None and (isinstance(input_tokens, int) or isinstance(output_tokens, int)):
        metrics.add_tokens(input_tokens, output_tokens, computed_total)


def _start_chat_generation_context(
    model: Any,
    messages: Any,
    tools_to_call_from: Any,
    kwargs: Mapping[str, Any],
    *,
    is_streaming: bool,
) -> tuple[_AgentFrameworkChatGenerationContext, str]:
    model_id = _get_model_id(model) or str(kwargs.get("model") or "unknown")
    provider = _get_active_provider() or _infer_provider(model)

    attrs: dict[str, Any] = {
        "sentry.op": OP.GEN_AI_CHAT,
        "sentry.origin": SmolagentsIntegration.origin,
        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
        SPANDATA.GEN_AI_REQUEST_MODEL: model_id,
        SPANDATA.GEN_AI_RESPONSE_STREAMING: is_streaming,
    }
    if provider:
        attrs[SPANDATA.GEN_AI_PROVIDER_NAME] = provider
        attrs[SPANDATA.GEN_AI_SYSTEM] = provider

    context = _AgentFrameworkChatGenerationContext(
        name=f"chat {model_id}",
        attributes=attrs,
    )
    with capture_internal_exceptions():
        _apply_common_context_attributes(context.span)
        _set_model_request_attributes(context.span, model, messages, tools_to_call_from, kwargs)
    return context, model_id


def _count_agent_memory_steps(agent: MultiStepAgent) -> int:
    steps = getattr(getattr(agent, "memory", None), "steps", None) or []
    return sum(1 for step in steps if isinstance(step, (ActionStep, PlanningStep)))


def _populate_agent_input_attributes(agent: MultiStepAgent, span: Span, task: Any) -> None:
    if not _should_collect_ai_data("inputs"):
        return

    init_messages: list[dict[str, Any]] = []
    system_prompt = getattr(agent, "system_prompt", None)
    if system_prompt:
        init_messages.append({"role": "system", "content": str(system_prompt)})
        span.set_attribute(
            SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS,
            json.dumps([{"type": "text", "content": str(system_prompt)}]),
        )
    if task is not None:
        task_str = str(task)
        init_messages.append({"role": "user", "content": task_str})
        span.set_attribute(SPANDATA.GEN_AI_USER_MESSAGE, task_str)

    if init_messages:
        set_data_normalized(span, SPANDATA.GEN_AI_REQUEST_MESSAGES, init_messages, unpack=False)
        otel_input = _to_otel_input_messages(init_messages)
        if otel_input:
            span.set_attribute(SPANDATA.GEN_AI_INPUT_MESSAGES, safe_serialize(otel_input))

    _set_available_tools_attributes(span, getattr(agent, "tools", None))


def _finalize_agent_span(
    agent: MultiStepAgent,
    span: Span,
    result: Any,
    *,
    pre_step_count: int,
    metrics: _RunMetrics,
    has_result: bool,
) -> None:
    with capture_internal_exceptions():
        total_memory_steps = _count_agent_memory_steps(agent)
        turn_steps = max(0, total_memory_steps - pre_step_count)
        span.set_attribute("smolagents.turn_steps", turn_steps)
        span.set_attribute("smolagents.memory_steps_total", total_memory_steps)
        span.set_attribute("smolagents.steps_count", turn_steps)

        span.set_attribute("smolagents.tool_calls_count", metrics.tool_calls_count)
        span.set_attribute("smolagents.tool_error_count", metrics.tool_error_count)
        span.set_attribute("smolagents.interpreter_error_count", metrics.interpreter_error_count)
        span.set_attribute("smolagents.chat_calls_count", metrics.chat_calls_count)
        span.set_attribute("smolagents.total_input_tokens", metrics.total_input_tokens)
        span.set_attribute("smolagents.total_output_tokens", metrics.total_output_tokens)
        span.set_attribute("smolagents.total_tokens", metrics.total_tokens)

        if not has_result or not _should_collect_ai_data("outputs"):
            return

        output = result.output if isinstance(result, RunResult) else result
        if output is None:
            return
        text_output = output if isinstance(output, (str, int, float, bool)) else safe_serialize(output)
        set_data_normalized(span, SPANDATA.GEN_AI_RESPONSE_TEXT, text_output, unpack=False)
        span.set_attribute(
            SPANDATA.GEN_AI_OUTPUT_MESSAGES,
            json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": str(text_output)}]}]),
        )


def _wrap_agent_run(orig_run: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig_run, _WRAPPED_ATTR, False):
        return orig_run

    @wraps(orig_run)
    def wrapped_run(self: MultiStepAgent, *args: Any, **kwargs: Any) -> Any:
        client = sentry_sdk.get_client()
        if client.get_integration(SmolagentsIntegration) is None:
            return orig_run(self, *args, **kwargs)

        task = kwargs.get("task", args[0] if args else "")
        stream = bool(kwargs.get("stream", args[1] if len(args) > 1 else False))
        reset = bool(kwargs.get("reset", args[2] if len(args) > 2 else True))
        max_steps = kwargs.get("max_steps", args[5] if len(args) > 5 else None)
        effective_max_steps = max_steps or getattr(self, "max_steps", None)
        pre_step_count = 0 if reset else _count_agent_memory_steps(self)

        agent_name = _AGENT_NAME_OVERRIDE_VAR.get() or getattr(self, "name", None) or type(self).__name__
        model = getattr(self, "model", None)
        model_id = _get_model_id(model)
        provider = _infer_provider(model)

        attrs: dict[str, Any] = {
            "sentry.op": OP.GEN_AI_INVOKE_AGENT,
            "sentry.origin": SmolagentsIntegration.origin,
            SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
            SPANDATA.GEN_AI_AGENT_NAME: agent_name,
            "smolagents.agent_type": type(self).__name__,
            "smolagents.harness_version": getattr(smolagents, "__version__", "unknown"),
        }
        if effective_max_steps is not None:
            attrs["smolagents.max_steps"] = int(effective_max_steps)
        if model_id:
            attrs[SPANDATA.GEN_AI_REQUEST_MODEL] = model_id
        if provider:
            attrs[SPANDATA.GEN_AI_PROVIDER_NAME] = provider
            attrs[SPANDATA.GEN_AI_SYSTEM] = provider

        conv_id = get_conversation_id()
        if conv_id:
            attrs[SPANDATA.GEN_AI_CONVERSATION_ID] = conv_id

        extra_meta = _METADATA_VAR.get()
        if extra_meta:
            for meta_key, meta_val in extra_meta.items():
                attrs[str(meta_key)] = meta_val

        metrics = _RunMetrics()

        if stream:
            span = sentry_sdk.start_span(name=f"invoke_agent {agent_name}", attributes=attrs)
            seg_id = _register_segment_state(span, agent_name=agent_name, provider=provider, metrics=metrics)
            name_token = _ACTIVE_AGENT_NAME_VAR.set(agent_name)
            provider_token = _ACTIVE_PROVIDER_VAR.set(provider)
            metrics_token = _RUN_METRICS_VAR.set(metrics)
            with capture_internal_exceptions():
                _populate_agent_input_attributes(self, span, task)

            try:
                stream_gen = orig_run(self, *args, **kwargs)
            except Exception as exc:
                exc_info = sys.exc_info()
                _mark_span_error(span, exc, handled=False)
                _finalize_agent_span(
                    self, span, None, pre_step_count=pre_step_count, metrics=metrics, has_result=False
                )
                span.__exit__(*exc_info)
                _unregister_segment_state(seg_id)
                with capture_internal_exceptions():
                    _RUN_METRICS_VAR.reset(metrics_token)
                with capture_internal_exceptions():
                    _ACTIVE_PROVIDER_VAR.reset(provider_token)
                with capture_internal_exceptions():
                    _ACTIVE_AGENT_NAME_VAR.reset(name_token)
                reraise(*exc_info)

            return _wrap_agent_stream(
                stream_gen,
                agent=self,
                span=span,
                seg_id=seg_id,
                pre_step_count=pre_step_count,
                metrics=metrics,
                name_token=name_token,
                provider_token=provider_token,
                metrics_token=metrics_token,
            )

        with sentry_sdk.start_span(name=f"invoke_agent {agent_name}", attributes=attrs) as span:
            seg_id = _register_segment_state(span, agent_name=agent_name, provider=provider, metrics=metrics)
            name_token = _ACTIVE_AGENT_NAME_VAR.set(agent_name)
            provider_token = _ACTIVE_PROVIDER_VAR.set(provider)
            metrics_token = _RUN_METRICS_VAR.set(metrics)
            result: Any = None
            succeeded = False
            try:
                with capture_internal_exceptions():
                    _populate_agent_input_attributes(self, span, task)
                result = orig_run(self, *args, **kwargs)
                succeeded = True
                return result
            except Exception as exc:
                _mark_span_error(span, exc, handled=False)
                raise
            finally:
                _finalize_agent_span(
                    self,
                    span,
                    result,
                    pre_step_count=pre_step_count,
                    metrics=metrics,
                    has_result=succeeded,
                )
                _unregister_segment_state(seg_id)
                with capture_internal_exceptions():
                    _RUN_METRICS_VAR.reset(metrics_token)
                with capture_internal_exceptions():
                    _ACTIVE_PROVIDER_VAR.reset(provider_token)
                with capture_internal_exceptions():
                    _ACTIVE_AGENT_NAME_VAR.reset(name_token)

    setattr(wrapped_run, _WRAPPED_ATTR, True)
    return wrapped_run


def _wrap_agent_stream(
    gen: Generator[Any, None, None],
    *,
    agent: MultiStepAgent,
    span: Span,
    seg_id: Optional[str],
    pre_step_count: int,
    metrics: _RunMetrics,
    name_token: Any,
    provider_token: Any,
    metrics_token: Any,
) -> Generator[Any, None, None]:
    final_output: Any = None
    succeeded = False
    exc_info: Any = (None, None, None)
    try:
        for item in gen:
            if isinstance(item, FinalAnswerStep):
                final_output = item.output
            yield item
        succeeded = True
    except GeneratorExit:
        raise
    except Exception as exc:
        exc_info = sys.exc_info()
        _mark_span_error(span, exc, handled=False)
        raise
    finally:
        # Close the inner generator BEFORE exiting the parent span so any open
        # child span (e.g. gen_ai.chat during generate_stream) unwinds in LIFO order.
        if hasattr(gen, "close"):
            with capture_internal_exceptions():
                gen.close()
        _finalize_agent_span(
            agent,
            span,
            final_output,
            pre_step_count=pre_step_count,
            metrics=metrics,
            has_result=succeeded or final_output is not None,
        )
        span.__exit__(*exc_info)
        _unregister_segment_state(seg_id)
        with capture_internal_exceptions():
            _RUN_METRICS_VAR.reset(metrics_token)
        with capture_internal_exceptions():
            _ACTIVE_PROVIDER_VAR.reset(provider_token)
        with capture_internal_exceptions():
            _ACTIVE_AGENT_NAME_VAR.reset(name_token)


def _wrap_model_generate(orig_generate: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig_generate, _WRAPPED_ATTR, False):
        return orig_generate

    @wraps(orig_generate)
    def wrapped_generate(self: Model, *args: Any, **kwargs: Any) -> Any:
        client = sentry_sdk.get_client()
        if client.get_integration(SmolagentsIntegration) is None or _IN_MODEL_GENERATE_VAR.get():
            return orig_generate(self, *args, **kwargs)

        messages = kwargs.get("messages", args[0] if args else None)
        tools_to_call_from = kwargs.get("tools_to_call_from", args[3] if len(args) > 3 else None)

        metrics = _get_active_run_metrics()
        if metrics is not None:
            metrics.inc_chat_calls()

        context, model_id = _start_chat_generation_context(
            self,
            messages,
            tools_to_call_from,
            kwargs,
            is_streaming=False,
        )
        with context:
            gen_token = _IN_MODEL_GENERATE_VAR.set(True)
            try:
                chat_message = orig_generate(self, *args, **kwargs)
            except Exception as exc:
                _mark_span_error(context.span, exc, handled=False)
                raise
            finally:
                with capture_internal_exceptions():
                    _IN_MODEL_GENERATE_VAR.reset(gen_token)

            with capture_internal_exceptions():
                _set_model_response_attributes(context.span, chat_message, model_id)
            return chat_message

    setattr(wrapped_generate, _WRAPPED_ATTR, True)
    return wrapped_generate


def _wrap_model_generate_stream(orig_stream: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig_stream, _WRAPPED_ATTR, False):
        return orig_stream

    @wraps(orig_stream)
    def wrapped_generate_stream(self: Model, *args: Any, **kwargs: Any) -> Generator[Any, None, None]:
        client = sentry_sdk.get_client()
        if client.get_integration(SmolagentsIntegration) is None or _IN_MODEL_GENERATE_VAR.get():
            return orig_stream(self, *args, **kwargs)

        messages = kwargs.get("messages", args[0] if args else None)
        tools_to_call_from = kwargs.get("tools_to_call_from", args[3] if len(args) > 3 else None)

        metrics = _get_active_run_metrics()
        if metrics is not None:
            metrics.inc_chat_calls()

        context, model_id = _start_chat_generation_context(
            self,
            messages,
            tools_to_call_from,
            kwargs,
            is_streaming=True,
        )
        gen_token = _IN_MODEL_GENERATE_VAR.set(True)
        try:
            stream_iter = orig_stream(self, *args, **kwargs)
        except Exception as exc:
            exc_info = sys.exc_info()
            _mark_span_error(context.span, exc, handled=False)
            context.__exit__(*exc_info)
            with capture_internal_exceptions():
                _IN_MODEL_GENERATE_VAR.reset(gen_token)
            reraise(*exc_info)

        def _stream_wrapper() -> Generator[Any, None, None]:
            deltas: list[Any] = []
            exc_info: Any = (None, None, None)
            try:
                for delta in stream_iter:
                    deltas.append(delta)
                    yield delta
            except GeneratorExit:
                raise
            except Exception as exc:
                exc_info = sys.exc_info()
                _mark_span_error(context.span, exc, handled=False)
                raise
            finally:
                if hasattr(stream_iter, "close"):
                    with capture_internal_exceptions():
                        stream_iter.close()
                if exc_info[1] is None and deltas:
                    with capture_internal_exceptions():
                        agglomerated = agglomerate_stream_deltas(deltas)
                        _set_model_response_attributes(context.span, agglomerated, model_id)
                context.__exit__(*exc_info)
                with capture_internal_exceptions():
                    _IN_MODEL_GENERATE_VAR.reset(gen_token)

        return _stream_wrapper()

    setattr(wrapped_generate_stream, _WRAPPED_ATTR, True)
    return wrapped_generate_stream


def _wrap_execute_tool_call(orig_exec: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig_exec, _WRAPPED_ATTR, False):
        return orig_exec

    @wraps(orig_exec)
    def wrapped_execute_tool_call(
        self: ToolCallingAgent, tool_name: str, arguments: Any, *args: Any, **kwargs: Any
    ) -> Any:
        client = sentry_sdk.get_client()
        if client.get_integration(SmolagentsIntegration) is None:
            return orig_exec(self, tool_name, arguments, *args, **kwargs)

        available_tools = {
            **(getattr(self, "tools", None) or {}),
            **(getattr(self, "managed_agents", None) or {}),
        }
        tool_obj = available_tools.get(tool_name)
        tool_description = getattr(tool_obj, "description", None)
        metrics = _get_active_run_metrics()
        if metrics is not None:
            metrics.inc_tool_calls()

        with sentry_sdk.new_scope():
            attrs = _build_tool_span_attributes(tool_name, tool_description)
            with sentry_sdk.start_span(name=f"execute_tool {tool_name}".strip(), attributes=attrs) as span:
                with capture_internal_exceptions():
                    _apply_common_context_attributes(span)
                    _set_tool_input_attribute(span, arguments)

                skip_id = id(tool_obj) if isinstance(tool_obj, Tool) else None
                skip_token = _SKIP_TOOL_ID_VAR.set(skip_id)
                try:
                    result = orig_exec(self, tool_name, arguments, *args, **kwargs)
                except Exception as exc:
                    if metrics is not None:
                        metrics.inc_tool_errors()
                    _mark_span_error(span, exc, handled=True)
                    raise
                finally:
                    with capture_internal_exceptions():
                        _SKIP_TOOL_ID_VAR.reset(skip_token)

                with capture_internal_exceptions():
                    _set_tool_output_attribute(span, result)
                return result

    setattr(wrapped_execute_tool_call, _WRAPPED_ATTR, True)
    return wrapped_execute_tool_call


def _wrap_python_executor_call(orig_call: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig_call, _WRAPPED_ATTR, False):
        return orig_call

    @wraps(orig_call)
    def wrapped_executor_call(self: Any, code_action: str, *args: Any, **kwargs: Any) -> Any:
        client = sentry_sdk.get_client()
        if client.get_integration(SmolagentsIntegration) is None:
            return orig_call(self, code_action, *args, **kwargs)

        metrics = _get_active_run_metrics()
        if metrics is not None:
            metrics.inc_tool_calls()

        attrs = _build_tool_span_attributes(
            "python_interpreter",
            "Executes Python code in smolagents PythonExecutor.",
        )
        with sentry_sdk.start_span(name="execute_tool python_interpreter", attributes=attrs) as span:
            with capture_internal_exceptions():
                _apply_common_context_attributes(span)
                _set_tool_input_attribute(span, code_action)

            try:
                code_output = orig_call(self, code_action, *args, **kwargs)
            except Exception as exc:
                if metrics is not None:
                    metrics.inc_interpreter_errors()
                _mark_span_error(span, exc, handled=True)
                raise

            with capture_internal_exceptions():
                payload = {
                    "output": getattr(code_output, "output", code_output),
                    "logs": getattr(code_output, "logs", ""),
                    "is_final_answer": getattr(code_output, "is_final_answer", False),
                }
                _set_tool_output_attribute(span, payload)
            return code_output

    setattr(wrapped_executor_call, _WRAPPED_ATTR, True)
    return wrapped_executor_call


def _wrap_tool_call(orig_call: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig_call, _WRAPPED_ATTR, False):
        return orig_call

    @wraps(orig_call)
    def wrapped_tool_call(self: Tool, *args: Any, **kwargs: Any) -> Any:
        client = sentry_sdk.get_client()
        if client.get_integration(SmolagentsIntegration) is None:
            return orig_call(self, *args, **kwargs)

        if _SKIP_TOOL_ID_VAR.get() == id(self):
            token = _SKIP_TOOL_ID_VAR.set(None)
            try:
                return orig_call(self, *args, **kwargs)
            finally:
                with capture_internal_exceptions():
                    _SKIP_TOOL_ID_VAR.reset(token)

        metrics = _get_active_run_metrics()
        if metrics is not None:
            metrics.inc_tool_calls()

        tool_name = getattr(self, "name", None) or type(self).__name__
        tool_description = getattr(self, "description", None)
        display_kwargs = {k: v for k, v in kwargs.items() if k != "sanitize_inputs_outputs"}

        attrs = _build_tool_span_attributes(tool_name, tool_description)
        with sentry_sdk.start_span(name=f"execute_tool {tool_name}".strip(), attributes=attrs) as span:
            with capture_internal_exceptions():
                _apply_common_context_attributes(span)
                _set_tool_input_attribute(span, _format_tool_input(self, args, display_kwargs))

            try:
                result = orig_call(self, *args, **kwargs)
            except Exception as exc:
                if metrics is not None:
                    metrics.inc_tool_errors()
                _mark_span_error(span, exc, handled=True)
                raise

            with capture_internal_exceptions():
                _set_tool_output_attribute(span, result)
            return result

    setattr(wrapped_tool_call, _WRAPPED_ATTR, True)
    return wrapped_tool_call


def _iter_subclasses(base_cls: type[Any]) -> Iterator[type[Any]]:
    for subcls in base_cls.__subclasses__():
        yield subcls
        yield from _iter_subclasses(subcls)


def _patch_model_class(cls: type[Model]) -> None:
    raw_generate = cls.__dict__.get("generate")
    if callable(raw_generate):
        setattr(cls, "generate", _wrap_model_generate(raw_generate))
    raw_stream = cls.__dict__.get("generate_stream")
    if callable(raw_stream):
        setattr(cls, "generate_stream", _wrap_model_generate_stream(raw_stream))


class SmolagentsIntegration(Integration):
    """Sentry integration for HuggingFace smolagents (CodeAgent, ToolCallingAgent, Models, Tools)."""

    identifier = "smolagents"
    origin = f"auto.ai.{identifier}"

    @staticmethod
    def setup_once() -> None:
        MultiStepAgent.run = _wrap_agent_run(MultiStepAgent.run)  # type: ignore[method-assign]
        ToolCallingAgent.execute_tool_call = _wrap_execute_tool_call(  # type: ignore[method-assign]
            ToolCallingAgent.execute_tool_call
        )
        LocalPythonExecutor.__call__ = _wrap_python_executor_call(LocalPythonExecutor.__call__)  # type: ignore[method-assign]
        if RemotePythonExecutor is not None and hasattr(RemotePythonExecutor, "__call__"):
            RemotePythonExecutor.__call__ = _wrap_python_executor_call(  # type: ignore[method-assign]
                RemotePythonExecutor.__call__
            )
        Tool.__call__ = _wrap_tool_call(Tool.__call__)  # type: ignore[method-assign]
        if "__call__" in PipelineTool.__dict__:
            PipelineTool.__call__ = _wrap_tool_call(PipelineTool.__call__)  # type: ignore[method-assign]

        _patch_model_class(Model)
        for subcls in _iter_subclasses(Model):
            _patch_model_class(subcls)

        orig_init_subclass = Model.__dict__.get("__init_subclass__")

        @classmethod  # type: ignore[misc]
        def _wrapped_init_subclass(cls: type[Model], **kwargs: Any) -> None:
            if orig_init_subclass is not None:
                raw_fn = getattr(orig_init_subclass, "__func__", orig_init_subclass)
                raw_fn(cls, **kwargs)
            else:
                super(Model, cls).__init_subclass__(**kwargs)
            _patch_model_class(cls)

        if not getattr(Model.__dict__.get("__init_subclass__"), _WRAPPED_ATTR, False):
            setattr(_wrapped_init_subclass, _WRAPPED_ATTR, True)
            Model.__init_subclass__ = _wrapped_init_subclass  # type: ignore[assignment]
