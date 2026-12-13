"""Record a real, zero-mock live run on the FastAPI Web Demo UI into docs/live_clip.mp4 via Playwright."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

PORT = 8016
BASE_URL = f"http://127.0.0.1:{PORT}"
VIEWPORT = {"width": 1440, "height": 900}
CANDIDATE_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b")
OUT_MP4 = Path("docs/live_clip.mp4")

CURSOR_INIT_JS = """
(() => {
  window.addEventListener('DOMContentLoaded', () => {
    const cur = document.createElement('div');
    cur.id = '__demo_cursor';
    Object.assign(cur.style, {
      position: 'fixed',
      left: '720px',
      top: '450px',
      width: '18px',
      height: '18px',
      borderRadius: '50%',
      background: 'rgba(180, 167, 245, 0.92)',
      border: '2px solid #141415',
      boxShadow: '0 0 0 3px rgba(124, 102, 220, 0.35)',
      pointerEvents: 'none',
      zIndex: '999999',
      transform: 'translate(-50%, -50%)',
      transition: 'transform 90ms ease',
    });
    document.body.appendChild(cur);
    document.addEventListener('mousemove', (e) => {
      cur.style.left = e.clientX + 'px';
      cur.style.top = e.clientY + 'px';
    }, { passive: true });
    document.addEventListener('mousedown', () => {
      cur.style.transform = 'translate(-50%, -50%) scale(0.78)';
    }, { passive: true });
    document.addEventListener('mouseup', () => {
      cur.style.transform = 'translate(-50%, -50%) scale(1)';
    }, { passive: true });
  });
})();
"""


def probe_duration(ffmpeg_exe: str, media_path: Path) -> float:
    proc = subprocess.run([ffmpeg_exe, "-i", str(media_path)], capture_output=True, text=True, check=False)
    match = re.search(r"Duration:\s+(\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not parse duration for {media_path}")
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def glide_mouse(page: Page, selector: str, *, steps: int = 22) -> tuple[float, float]:
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box is None:
        raise RuntimeError(f"Element {selector!r} has no bounding box")
    cx = box["x"] + box["width"] / 2.0
    cy = box["y"] + box["height"] / 2.0
    page.mouse.move(cx, cy, steps=steps)
    return cx, cy


def start_demo_server(log_path: Path) -> tuple[subprocess.Popen[str], Any]:
    log_handle = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "sentry_smolagents.web.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--log-level",
            "info",
        ],
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{BASE_URL}/api/health", timeout=2.0)
            if resp.status_code == 200:
                return proc, log_handle
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    log_handle.close()
    raise RuntimeError(f"Web demo server on port {PORT} failed to start within 20s")


def record_single_attempt(model_id: str, tmp_dir: Path) -> tuple[Path, dict[str, Any]]:
    vid_dir = tmp_dir / f"vid_{model_id.replace('/', '_')}"
    vid_dir.mkdir(parents=True, exist_ok=True)
    run_payload: dict[str, Any] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport=VIEWPORT,
            device_scale_factor=1,
            record_video_dir=str(vid_dir),
            record_video_size=VIEWPORT,
        )
        context.add_init_script(CURSOR_INIT_JS)
        page = context.new_page()

        page.goto(f"{BASE_URL}/", wait_until="networkidle")
        page.wait_for_selector("#heroGrid .hero-btn.selected", timeout=15000)
        page.wait_for_function(
            "() => document.getElementById('healthPill')?.textContent?.includes('groq:ready')",
            timeout=15000,
        )
        time.sleep(1.5)

        # Ensure Hero Task B01, target model, and v2_adaptive are selected
        glide_mouse(page, '#heroGrid .hero-btn[data-task-id="B01"]', steps=16)
        page.locator('#heroGrid .hero-btn[data-task-id="B01"]').click()
        page.select_option("#modelSelect", model_id)
        page.select_option("#modeSelect", "v2_adaptive")
        time.sleep(0.7)

        # Glide smoothly to Run agent and click, capturing real /api/run JSON response
        glide_mouse(page, "#runBtn", steps=24)
        time.sleep(0.35)
        with page.expect_response(lambda r: r.url.endswith("/api/run"), timeout=90000) as resp_info:
            page.locator("#runBtn").click()
        api_resp = resp_info.value
        run_payload = api_resp.json()

        # Wait until live result card renders trace banner + answer
        page.wait_for_selector("#liveResultsGrid .trace-banner", timeout=15000)
        time.sleep(4.0)

        # Hover Open in Sentry link if rendered
        if page.locator("#liveResultsGrid .trace-link").count() > 0:
            glide_mouse(page, "#liveResultsGrid .trace-link", steps=22)
            time.sleep(1.5)

        # Switch to Benchmark analytics tab to show real V1 vs V2 bar chart
        glide_mouse(page, '.tab-btn[data-tab="analytics"]', steps=22)
        page.locator('.tab-btn[data-tab="analytics"]').click()
        page.wait_for_selector("#comparisonChartCard", state="visible", timeout=15000)
        time.sleep(2.5)

        video = page.video
        context.close()
        browser.close()
        webm_path = Path(video.path())

    return webm_path, run_payload


def transcode_to_mp4(webm_path: Path, out_mp4: Path, *, max_target_sec: float = 21.0) -> tuple[float, float]:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    raw_dur = probe_duration(ffmpeg, webm_path)

    # Gently speed up only if raw capture exceeded max_target_sec (keep 1.0x if already crisp!)
    speed = 1.0
    if raw_dur > max_target_sec:
        speed = min(1.5, raw_dur / 19.0)

    vf = f"setpts=PTS/{speed:.4f},fps=24,scale=1440:900:flags=lanczos"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(webm_path),
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    final_dur = probe_duration(ffmpeg, out_mp4)
    return raw_dur, final_dur


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="sentry_live_clip_") as tmp:
        tmp_dir = Path(tmp)
        server_log = tmp_dir / "uvicorn.log"
        server, log_handle = start_demo_server(server_log)
        try:
            chosen_webm: Path | None = None
            chosen_payload: dict[str, Any] = {}

            for model_id in CANDIDATE_MODELS:
                print(f"=== Recording live B01 run on {model_id} (v2_adaptive) ===")
                try:
                    webm_path, payload = record_single_attempt(model_id, tmp_dir)
                except Exception as exc:
                    print(f"[WARN] Attempt with {model_id} raised {type(exc).__name__}: {exc}")
                    continue

                print(
                    f"[RESULT] model={payload.get('model')} status={payload.get('status')} "
                    f"eval_passed={payload.get('eval_passed')} latency={payload.get('latency_s')}s "
                    f"tokens={payload.get('total_tokens')} trace_id={payload.get('trace_id')}"
                )
                chosen_webm = webm_path
                chosen_payload = payload
                if payload.get("status") == "ok" and payload.get("eval_passed") is True and payload.get("trace_id"):
                    break
                print(f"[FALLBACK] {model_id} did not cleanly pass; trying next model...")

            if chosen_webm is None:
                log_handle.flush()
                print("--- SERVER LOG TAIL ---")
                print(server_log.read_text(encoding="utf-8", errors="replace")[-1500:])
                raise RuntimeError("All candidate models failed to record a live clip.")

            raw_dur, final_dur = transcode_to_mp4(chosen_webm, OUT_MP4)
            size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
            summary = {
                "output": str(OUT_MP4),
                "raw_duration_s": round(raw_dur, 2),
                "final_duration_s": round(final_dur, 2),
                "size_mb": round(size_mb, 2),
                "model": chosen_payload.get("model"),
                "mode": chosen_payload.get("mode"),
                "routed_agent_type": chosen_payload.get("routed_agent_type"),
                "status": chosen_payload.get("status"),
                "eval_passed": chosen_payload.get("eval_passed"),
                "latency_s": chosen_payload.get("latency_s"),
                "total_tokens": chosen_payload.get("total_tokens"),
                "trace_id": chosen_payload.get("trace_id"),
                "sentry_trace_url": chosen_payload.get("sentry_trace_url"),
            }
            print("\n=== LIVE CLIP SUMMARY ===")
            print(json.dumps(summary, indent=2))
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
            log_handle.close()
            print(f"Temporary Web Demo server cleanly terminated (returncode={server.returncode})")


if __name__ == "__main__":
    main()
