"""Inspect the local environment, sentry-sdk gen_ai constants, smolagents APIs, and active Groq models."""

from __future__ import annotations

import importlib.metadata
import inspect
import os
import pkgutil
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv


def _safe_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def inspect_versions() -> None:
    print("=== 1. VERSIONS ===")
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    for pkg in ("sentry-sdk", "smolagents", "openai", "httpx", "pytest", "python-dotenv"):
        print(f"{pkg}: {_safe_version(pkg)}")


def inspect_sentry_consts() -> None:
    import sentry_sdk.consts as consts
    import sentry_sdk.integrations as integrations_pkg

    print("\n=== 2. SENTRY OP CONSTANTS (GEN_AI / AI) ===")
    op_cls = consts.OP
    for name in sorted(dir(op_cls)):
        if name.startswith("_"):
            continue
        val = getattr(op_cls, name)
        if "GEN_AI" in name.upper() or "gen_ai" in str(val).lower() or "AI" in name.upper():
            print(f"OP.{name} = {val!r}")

    print("\n=== 3. SENTRY SPANDATA CONSTANTS (GEN_AI / AI) ===")
    sd_cls = consts.SPANDATA
    for name in sorted(dir(sd_cls)):
        if name.startswith("_"):
            continue
        val = getattr(sd_cls, name)
        if (
            "GEN_AI" in name.upper()
            or "gen_ai" in str(val).lower()
            or "AI_" in name.upper()
            or "CONVERSATION" in name.upper()
        ):
            print(f"SPANDATA.{name} = {val!r}")

    print("\n=== 4. SENTRY INTEGRATIONS ===")
    int_dir = Path(integrations_pkg.__file__).parent
    mods = sorted(m.name for m in pkgutil.iter_modules([str(int_dir)]))
    print(f"All sentry_sdk.integrations modules ({len(mods)}): {', '.join(mods)}")

    ai_keywords = (
        "openai",
        "anthropic",
        "pydantic_ai",
        "langgraph",
        "langchain",
        "huggingface",
        "mcp",
        "litellm",
        "cohere",
        "google_genai",
        "gemini",
        "ray",
    )
    ai_mods = [m for m in mods if any(k in m.lower() for k in ai_keywords)]
    print(f"AI-related integrations: {ai_mods}")
    print(f"Integrations dir: {int_dir}")


def _print_sig(obj: object, attr: str) -> None:
    target = getattr(obj, attr, None)
    if target is None:
        print(f"  {obj.__name__}.{attr}: <MISSING>")
        return
    try:
        sig = inspect.signature(target)
        print(f"  {obj.__name__}.{attr}{sig}")
    except (TypeError, ValueError):
        print(f"  {obj.__name__}.{attr}: <uninspectable: {target!r}>")


def inspect_smolagents() -> None:
    import smolagents
    import smolagents.agents as agents_mod
    import smolagents.local_python_executor as lpe_mod
    import smolagents.memory as memory_mod
    import smolagents.models as models_mod
    import smolagents.tools as tools_mod

    print("\n=== 5. SMOLAGENTS API SIGNATURES ===")
    print(f"smolagents.__version__ = {getattr(smolagents, '__version__', 'unknown')}")

    for cls in (agents_mod.MultiStepAgent, agents_mod.ToolCallingAgent, agents_mod.CodeAgent):
        print(f"\nClass: {cls.__module__}.{cls.__name__} (bases: {[b.__name__ for b in cls.__bases__]})")
        for m in ("__init__", "run", "step", "_step_stream", "_execute_step", "provide_final_answer"):
            if hasattr(cls, m):
                _print_sig(cls, m)

    print(f"\nModels in {models_mod.__name__}:")
    for cls in (models_mod.Model, models_mod.OpenAIServerModel):
        print(f"Class: {cls.__module__}.{cls.__name__}")
        for m in ("__init__", "__call__", "generate", "generate_stream", "parse_tool_calls"):
            if hasattr(cls, m):
                _print_sig(cls, m)

    print(f"\nTools in {tools_mod.__name__}:")
    cls = tools_mod.Tool
    print(f"Class: {cls.__module__}.{cls.__name__}")
    for m in ("__init__", "__call__", "forward"):
        if hasattr(cls, m):
            _print_sig(cls, m)

    print(f"\nLocalPythonExecutor in {lpe_mod.__name__}:")
    cls = lpe_mod.LocalPythonExecutor
    print(f"Class: {cls.__module__}.{cls.__name__}")
    for m in ("__init__", "__call__", "send_tools", "send_variables"):
        if hasattr(cls, m):
            _print_sig(cls, m)

    print(f"\nMemory / TokenUsage classes in {memory_mod.__name__}:")
    for cls_name in ("ActionStep", "TaskStep", "PlanningStep"):
        if hasattr(memory_mod, cls_name):
            cls = getattr(memory_mod, cls_name)
            dc_fields = getattr(cls, "__dataclass_fields__", None)
            if dc_fields:
                print(f"  {cls_name} fields: {list(dc_fields.keys())}")
    for mod in (models_mod, memory_mod):
        if hasattr(mod, "TokenUsage"):
            cls = getattr(mod, "TokenUsage")
            dc_fields = getattr(cls, "__dataclass_fields__", None)
            print(f"  {cls.__module__}.TokenUsage fields: {list(dc_fields.keys()) if dc_fields else dir(cls)}")
        if hasattr(mod, "ChatMessage"):
            cls = getattr(mod, "ChatMessage")
            dc_fields = getattr(cls, "__dataclass_fields__", None)
            print(f"  {cls.__module__}.ChatMessage fields: {list(dc_fields.keys()) if dc_fields else [a for a in dir(cls) if not a.startswith('_')]}")


def inspect_groq_models() -> None:
    print("\n=== 6. GROQ ACTIVE MODELS (/openai/v1/models) ===")
    load_dotenv()
    has_sentry_dsn = bool(os.environ.get("SENTRY_DSN"))
    has_groq_key = bool(os.environ.get("GROQ_API_KEY"))
    print(f"Env check -> SENTRY_DSN configured: {has_sentry_dsn}, GROQ_API_KEY configured: {has_groq_key}")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("GROQ_API_KEY is missing; skipping Groq model query.")
        return

    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        print(f"Failed to query Groq models: {type(exc).__name__}: {exc}")
        return

    models = payload.get("data", [])
    models_sorted = sorted(models, key=lambda m: m.get("id", ""))
    print(f"Total models returned: {len(models_sorted)}")
    for m in models_sorted:
        mid = m.get("id", "")
        owned_by = m.get("owned_by", "")
        active = m.get("active", True)
        ctx = m.get("context_window", "")
        print(f"  - {mid} | owned_by={owned_by} | active={active} | context_window={ctx}")


def main() -> None:
    inspect_versions()
    inspect_sentry_consts()
    inspect_smolagents()
    inspect_groq_models()


if __name__ == "__main__":
    main()
