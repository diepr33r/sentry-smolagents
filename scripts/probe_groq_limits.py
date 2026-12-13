"""Probe live Groq Free Tier x-ratelimit-* headers across target open-weight models (no secrets logged)."""

from __future__ import annotations

import os
import time

import httpx
from dotenv import load_dotenv

MODELS = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in environment/.env.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    print(
        "| Model | Status | Latency (s) | limit-req (RPD/RPM) | rem-req | reset-req | limit-tok (TPM) | rem-tok | reset-tok |"
    )
    print("|---|---:|---:|---:|---:|---|---:|---:|---|")

    with httpx.Client(timeout=30.0) as client:
        for model_id in MODELS:
            t0 = time.perf_counter()
            resp = client.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply with OK"}],
                    "max_tokens": 8,
                    "temperature": 0,
                },
            )
            dt = time.perf_counter() - t0
            rl = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-ratelimit")}
            print(
                f"| `{model_id}` | {resp.status_code} | {dt:.2f} | "
                f"{rl.get('x-ratelimit-limit-requests', '-')} | "
                f"{rl.get('x-ratelimit-remaining-requests', '-')} | "
                f"{rl.get('x-ratelimit-reset-requests', '-')} | "
                f"{rl.get('x-ratelimit-limit-tokens', '-')} | "
                f"{rl.get('x-ratelimit-remaining-tokens', '-')} | "
                f"{rl.get('x-ratelimit-reset-tokens', '-')} |"
            )
            extra_rl = {
                k: v
                for k, v in sorted(rl.items())
                if k
                not in {
                    "x-ratelimit-limit-requests",
                    "x-ratelimit-remaining-requests",
                    "x-ratelimit-reset-requests",
                    "x-ratelimit-limit-tokens",
                    "x-ratelimit-remaining-tokens",
                    "x-ratelimit-reset-tokens",
                }
            }
            if extra_rl:
                print(f"  extra headers ({model_id}): {extra_rl}")
            if resp.status_code != 200:
                print(f"  error body ({model_id}): {resp.text[:300]}")


if __name__ == "__main__":
    main()
