"""Pytest fixtures isolating Sentry SDK from real .env credentials and network flushes."""

from __future__ import annotations

import pytest
import sentry_sdk


@pytest.fixture(autouse=True)
def _isolate_sentry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local SENTRY_DSN env vars or active clients from flushing events over the network."""
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    yield
    sentry_sdk.init(dsn="", shutdown_timeout=0)
