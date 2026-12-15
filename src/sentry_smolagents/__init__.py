"""Sentry AI Agent Tracing integration for HuggingFace smolagents."""

from .integration import (
    SmolagentsIntegration,
    get_conversation_id,
    set_conversation_id,
    smolagents_trace_context,
)

__all__ = [
    "SmolagentsIntegration",
    "get_conversation_id",
    "set_conversation_id",
    "smolagents_trace_context",
]

__version__ = "0.2.1"
