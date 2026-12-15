"""Build a crisp 1080p narrated V2.2 demo video (docs/demo_video.mp4) using Pillow + edge-tts + ffmpeg."""

from __future__ import annotations

import asyncio
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH = 1920
HEIGHT = 1080
FPS = 24
VOICE = "en-US-AndrewNeural"
VOICE_RATE = "+22%"

BG = (13, 10, 22)           # #0d0a16
CARD = (25, 20, 42)         # #19142a
BORDER = (68, 54, 110)      # #44366e
PURPLE = (117, 83, 255)     # #7553ff
PURPLE_LT = (182, 162, 255)
EMERALD = (16, 185, 129)
EMERALD_BG = (6, 78, 59)
ROSE = (244, 63, 94)
ROSE_BG = (136, 19, 55)
AMBER = (245, 158, 11)
AMBER_BG = (146, 64, 14)
TEXT = (245, 242, 255)
MUTED = (168, 156, 204)
SUB_BG = (18, 14, 30)


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        cands = ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/lucon.ttf"]
    elif bold:
        cands = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
    else:
        cands = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        box = draw.textbbox((0, 0), test, font=fnt)
        if (box[2] - box[0]) <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_subtitle_dock(draw: ImageDraw.ImageDraw, subtitle: str, scene_tag: str, progress: float) -> None:
    """Dedicated bottom dock positioned safely above YouTube / HTML5 video player controls."""
    dock_y0 = 900
    draw.rectangle((0, dock_y0, WIDTH, HEIGHT), fill=SUB_BG)
    draw.line((0, dock_y0, WIDTH, dock_y0), fill=BORDER, width=2)
    draw.rectangle((0, dock_y0, int(WIDTH * max(0.02, min(1.0, progress))), dock_y0 + 4), fill=PURPLE)

    f_tag = font(17, bold=True)
    f_sub = font(24, bold=False)

    draw.text((48, dock_y0 + 12), scene_tag, font=f_tag, fill=PURPLE_LT)
    lines = wrap_text(draw, subtitle, f_sub, WIDTH - 96)[:2]
    y = dock_y0 + 40
    for ln in lines:
        draw.text((48, y), ln, font=f_sub, fill=TEXT)
        y += 32


def render_title_slide(subtitle: str, progress: float) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)

    draw.rounded_rectangle((84, 72, 560, 118), radius=23, fill=(45, 31, 92), outline=PURPLE, width=2)
    draw.text((112, 82), "SENTRY AGENT TRACING CHALLENGE 2026", font=font(20, bold=True), fill=PURPLE_LT)

    draw.text((84, 152), "sentry-smolagents  v0.2.0", font=font(76, bold=True), fill=TEXT)
    draw.text(
        (84, 248),
        "First-Class Sentry AI Agent Tracing for Hugging Face smolagents —",
        font=font(34, bold=False),
        fill=MUTED,
    )
    draw.text(
        (84, 294),
        'Putting the "30% Fewer Steps" Claim on Trial Across 133 Live-API Runs',
        font=font(34, bold=True),
        fill=PURPLE_LT,
    )

    cards = [
        (
            "1. SmolagentsIntegration",
            "sentry-sdk>=3.1.0,<4.0.0",
            "3-level nested gen_ai.* spans:\ninvoke_agent -> chat + python_interpreter -> tools\nZero duplicate gen_ai.chat spans",
            PURPLE,
        ),
        (
            "2. Zero-Mock Benchmark",
            "133 Clean Runs · 3 Models · 5 APIs",
            "77 V1 + 56 V2 turns (44 exact matched pairs)\n24 controlled same-model V2 Code vs Tool pairs\nDeterministic ground-truth evaluator",
            AMBER,
        ),
        (
            "3. Trace-Driven V2 Impact",
            "44 Matched Pairs: 22.7% -> 77.3%",
            "Wasted Tokens: 62.6% -> 18.3% (-60.9% tok/PASS)\nEst. Cost/PASS: -55.8% ($78.47 -> $34.66 / 10K)\nSteps claim: 120b p=0.001 vs Qwen reversal",
            EMERALD,
        ),
    ]
    cw = 556
    ch = 330
    gap = 42
    y0 = 408
    for idx, (ctitle, csub, cbody, accent) in enumerate(cards):
        x0 = 84 + idx * (cw + gap)
        draw.rounded_rectangle((x0, y0, x0 + cw, y0 + ch), radius=18, fill=CARD, outline=BORDER, width=2)
        draw.rounded_rectangle((x0, y0, x0 + cw, y0 + 10), radius=6, fill=accent)
        draw.text((x0 + 28, y0 + 34), ctitle, font=font(28, bold=True), fill=TEXT)
        draw.text((x0 + 28, y0 + 76), csub, font=font(20, bold=True), fill=accent)
        yy = y0 + 128
        for ln in cbody.split("\n"):
            draw.text((x0 + 28, yy), ln, font=font(21), fill=MUTED)
            yy += 42

    draw.text(
        (84, 796),
        "MIT Open Source  ·  Tag v0.2.0  ·  22/22 pytest passing offline  ·  100% Real Sentry Traces",
        font=font(24, bold=True),
        fill=EMERALD,
    )
    draw_subtitle_dock(draw, subtitle, "SCENE 1 / 5 · THE GAP & ARCHITECTURE", progress)
    return im


def render_screenshot_slide(
    img_path: Path,
    header_title: str,
    header_badge: str,
    badge_color: tuple[int, int, int],
    subtitle: str,
    scene_tag: str,
    progress: float,
) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)

    draw.rectangle((0, 0, WIDTH, 74), fill=(18, 14, 30))
    draw.line((0, 74, WIDTH, 74), fill=BORDER, width=2)
    draw.rounded_rectangle((36, 16, 44, 58), radius=4, fill=PURPLE)
    draw.text((60, 20), header_title, font=font(27, bold=True), fill=TEXT)

    f_b = font(19, bold=True)
    bbox = draw.textbbox((0, 0), header_badge, font=f_b)
    bw = (bbox[2] - bbox[0]) + 30
    bx0 = WIDTH - 36 - bw
    draw.rounded_rectangle((bx0, 17, bx0 + bw, 57), radius=10, fill=badge_color)
    draw.text((bx0 + 15, 25), header_badge, font=f_b, fill=TEXT)

    stage_x0, stage_y0 = 30, 84
    stage_w, stage_h = WIDTH - 60, 808
    src = Image.open(img_path).convert("RGB")
    scale = min(stage_w / src.width, stage_h / src.height)
    nw, nh = int(round(src.width * scale)), int(round(src.height * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    if scale > 1.05:
        resized = resized.filter(ImageFilter.UnsharpMask(radius=0.9, percent=120, threshold=2))
    px = stage_x0 + (stage_w - nw) // 2
    py = stage_y0 + (stage_h - nh) // 2
    im.paste(resized, (px, py))
    draw.rectangle((px - 2, py - 2, px + nw + 2, py + nh + 2), outline=BORDER, width=2)

    draw_subtitle_dock(draw, subtitle, scene_tag, progress)
    return im


def render_video_frame_bg(
    header_title: str,
    header_badge: str,
    badge_color: tuple[int, int, int],
    subtitle: str,
    scene_tag: str,
    progress: float,
    *,
    video_w: int = 1294,
    video_h: int = 808,
) -> tuple[Image.Image, int, int, int, int]:
    """Render static 1920x1080 header + stage border + subtitle dock for a live video overlay beat."""
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)

    draw.rectangle((0, 0, WIDTH, 74), fill=(18, 14, 30))
    draw.line((0, 74, WIDTH, 74), fill=BORDER, width=2)
    draw.rounded_rectangle((36, 16, 44, 58), radius=4, fill=PURPLE)
    draw.text((60, 20), header_title, font=font(27, bold=True), fill=TEXT)

    f_b = font(19, bold=True)
    bbox = draw.textbbox((0, 0), header_badge, font=f_b)
    bw = (bbox[2] - bbox[0]) + 30
    bx0 = WIDTH - 36 - bw
    draw.rounded_rectangle((bx0, 17, bx0 + bw, 57), radius=10, fill=badge_color)
    draw.text((bx0 + 15, 25), header_badge, font=f_b, fill=TEXT)

    stage_x0, stage_y0 = 30, 84
    stage_w, stage_h = WIDTH - 60, 808
    px = stage_x0 + (stage_w - video_w) // 2
    py = stage_y0 + (stage_h - video_h) // 2
    draw.rectangle((px - 2, py - 2, px + video_w + 2, py + video_h + 2), outline=BORDER, width=2)

    draw_subtitle_dock(draw, subtitle, scene_tag, progress)
    return im, px, py, video_w, video_h


def render_verdict_end_slide(subtitle: str, progress: float) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)

    draw.rounded_rectangle((84, 58, 660, 104), radius=23, fill=EMERALD_BG, outline=EMERALD, width=2)
    draw.text((112, 68), 'VERDICT · "30% FEWER STEPS" ON TRIAL (V2.2)', font=font(20, bold=True), fill=(209, 250, 229))

    draw.text((84, 128), "133 Real Sentry Runs: v1.0-baseline  ->  v2.0-optimized", font=font(46, bold=True), fill=TEXT)

    # Left: Metrics table card (44 Exact Matched Pairs + Cost)
    lx0, ly0, lw, lh = 84, 218, 980, 648
    draw.rounded_rectangle((lx0, ly0, lx0 + lw, ly0 + lh), radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((lx0 + 32, ly0 + 26), "44 Exact Matched Pairs & Estimated Cost Efficiency", font=font(27, bold=True), fill=PURPLE_LT)

    rows = [
        ("Matched-Pair Pass Rate (44 pairs)", "22.7% (10/44)", "77.3% (34/44)", "+54.6 pp", EMERALD),
        ("All Clean Turns Pass Rate (77->56)", "22.1% (17/77)", "75.0% (42/56)", "+52.9 pp", EMERALD),
        ("Wasted Tokens Share (44 pairs)", "62.6% wasted", "18.3% wasted", "-44.3 pp", EMERALD),
        ("Tokens / Passing Task (44 pairs)", "23,529 tok", "9,189 tok", "-60.9%", EMERALD),
        ("Est. Cost / 10K Passes (44 pairs)", "$78.47", "$34.66", "-55.8%", EMERALD),
        ("API/Protocol Crashes & Max Steps", "45/77 (58.4%)", "0/56 (0.0%)", "-100.0%", EMERALD),
    ]
    ry = ly0 + 92
    for label, v1s, v2s, delta, col in rows:
        draw.line((lx0 + 28, ry - 12, lx0 + lw - 28, ry - 12), fill=(46, 36, 76), width=1)
        draw.text((lx0 + 32, ry), label, font=font(22, bold=True), fill=TEXT)
        draw.text((lx0 + 32, ry + 34), f"V1: {v1s}   ->   V2: {v2s}", font=font(20, mono=True), fill=MUTED)
        draw.text((lx0 + 755, ry + 14), delta, font=font(23, bold=True), fill=col)
        ry += 88

    # Right: Controlled Same-Model Verdict card (24 Pairs)
    rx0, ry0, rw, rh = 1096, 218, 740, 648
    draw.rounded_rectangle((rx0, ry0, rx0 + rw, ry0 + rh), radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((rx0 + 32, ry0 + 26), '24 Same-Model Pairs: "30% Fewer Steps"', font=font(27, bold=True), fill=PURPLE_LT)

    verdicts = [
        (
            "Sequential Caller · gpt-oss-120b (n=14)",
            "CONFIRMED: -56.1% steps (p=0.001), -29.4% tokens, 85.7% vs 42.9% pass ($23.20 vs $60.12 / 10K).",
            EMERALD,
        ),
        (
            "Parallel Caller · qwen3.8-27b (n=10)",
            "REVERSED: +5.0% steps (p=1.0), ToolCalling uses -18.9% tokens (p=0.0215) via 4x fan-out & 2.6x less output.",
            AMBER,
        ),
        (
            "Small Model Routing · gpt-oss-20b (n=4)",
            "CodeAgent 0/4 (tool_choice error) -> AdaptiveRouter rescues completion to 4/4 (100%).",
            ROSE,
        ),
    ]
    vy = ry0 + 92
    for vhead, vbody, vcol in verdicts:
        draw.rounded_rectangle((rx0 + 32, vy + 4, rx0 + 44, vy + 94), radius=5, fill=vcol)
        draw.text((rx0 + 62, vy), vhead, font=font(22, bold=True), fill=TEXT)
        lines = wrap_text(draw, vbody, font(19), rw - 104)
        yy = vy + 34
        for ln in lines:
            draw.text((rx0 + 62, yy), ln, font=font(19), fill=MUTED)
            yy += 26
        vy += 130

    draw.rounded_rectangle((rx0 + 32, ry0 + 506, rx0 + rw - 32, ry0 + 620), radius=14, fill=(38, 28, 74), outline=PURPLE, width=2)
    draw.text((rx0 + 54, ry0 + 522), "github.com/diepr33r/sentry-smolagents", font=font(24, bold=True), fill=TEXT)
    draw.text((rx0 + 54, ry0 + 564), "Tag v0.2.0  ·  MIT License  ·  22/22 pytest passing", font=font(20), fill=PURPLE_LT)

    draw_subtitle_dock(draw, subtitle, "SCENE 5 / 5 · VERDICT & OPEN SOURCE", progress)
    return im


@dataclass
class Beat:
    beat_id: str
    scene_tag: str
    narration: str
    subtitle: str
    kind: str  # "title" | "screenshot" | "video_clip" | "verdict"
    img_name: str = ""
    clip_path: str = ""
    header_title: str = ""
    header_badge: str = ""
    badge_color: tuple[int, int, int] = PURPLE


BEATS: list[Beat] = [
    Beat(
        beat_id="01_intro",
        scene_tag="SCENE 1 / 5 · THE GAP & ARCHITECTURE",
        narration=(
            "Hugging Face smolagents claims CodeAgent needs 30 percent fewer steps than tool calling. "
            "Since sentry-sdk lacked native support, I built sentry-smolagents v0.2.0 with three-level nested gen_ai spans "
            "and ran 133 clean live-API turns across three Groq models."
        ),
        subtitle='Built sentry-smolagents v0.2.0 (3-level nested gen_ai.* spans, 0 duplicate chat) & ran 133 clean live-API turns on 3 Groq models.',
        kind="title",
    ),
    Beat(
        beat_id="02_overview",
        scene_tag="SCENE 2 / 5 · SENTRY AI AGENTS TELEMETRY",
        narration=(
            "Sentry's AI Agents Overview tracked latency, tokens, and modeled cost live — "
            "capturing 317 LLM calls, 746,400 tokens, and 432 tool calls."
        ),
        subtitle="Sentry AI Agents Overview: 317 LLM calls, 746,400 tokens, 432 tool calls, and $0.263 Sentry-estimated cost traced live.",
        kind="screenshot",
        img_name="01_sentry_ai_agents_overview.png",
        header_title="Sentry AI Agents Overview · Live Production Telemetry",
        header_badge="746K TOKENS · 432 TOOLS",
        badge_color=PURPLE,
    ),
    Beat(
        beat_id="03_waterfall_b01",
        scene_tag="SCENE 2 / 5 · 3-LEVEL NESTED CODEAGENT WATERFALL",
        narration=(
            "On task B01, Sentry's nested waterfall shows CodeAgent executing five live PyPI calls "
            "inside one python_interpreter span — passing in one step and 3,197 tokens."
        ),
        subtitle="Task B01 (fe91c620): 1 step, 5 nested PyPI API calls inside python_interpreter, 3,197 tokens, 15.42s — PASS.",
        kind="screenshot",
        img_name="04_trace_b01_codeagent_waterfall.png",
        header_title="3-Level Nested Span Tree · CodeAgent on Task B01",
        header_badge="1 STEP · 3,197 TOK · PASS",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="04_v1_c02_spiral",
        scene_tag="SCENE 3 / 5 · WHAT WENT WRONG — RETRY SPIRAL",
        narration=(
            "Yet 65 percent of v1.0-baseline turns crashed, wasting 55 percent of all tokens. "
            "Sentry exposed agent bugs like C02 burning 30,232 tokens across six parse-retry steps."
        ),
        subtitle="V1 Agent Bug: Task C02 burned 30,232 tokens over 6 steps (97.8s) fighting AgentParsingError retries.",
        kind="screenshot",
        img_name="raw/05a_trace_c02_v1.png",
        header_title="v1.0-baseline Failure · Task C02 Retry Spiral (30,232 Tokens)",
        header_badge="6 STEPS · 30.2K TOK · FAIL",
        badge_color=ROSE_BG,
    ),
    Beat(
        beat_id="05_v1_b01_413",
        scene_tag="SCENE 3 / 5 · WHAT WENT WRONG — HTTP 413 PAYLOAD BLOAT",
        narration=(
            "Meanwhile, ToolCallingAgent stuffed 7.6 kilobytes of raw PyPI JSON per package into chat history — "
            "crashing with HTTP 413 after 16,071 tokens."
        ),
        subtitle="V1 Agent Bug: Raw 7.6 KB PyPI payloads blew past Groq's 8K TPM ceiling -> HTTP 413 crash at 16,071 tokens.",
        kind="screenshot",
        img_name="raw/05b_trace_b01_20b_v1.png",
        header_title="v1.0-baseline Failure · Task B01 HTTP 413 Payload Bloat",
        header_badge="16,071 TOK · HTTP 413 FAIL",
        badge_color=ROSE_BG,
    ),
    Beat(
        beat_id="06_a03_before",
        scene_tag="SCENE 4 / 5 · BEFORE (v1.0-baseline) — TASK A03",
        narration=(
            "Before our V2 fixes, Task A03 burned seven steps, 20,476 tokens, and two minutes before failing at Max Steps."
        ),
        subtitle="BEFORE (v1.0-baseline · Trace 8b598cba): 7 steps, 26 spans, 20,476 tokens, 126.7s -> MAX STEPS FAIL.",
        kind="screenshot",
        img_name="raw/07a_trace_a03_v1.png",
        header_title="BEFORE (v1.0-baseline) · Task A03 Retry Spiral (FAIL)",
        header_badge="7 STEPS · 20.5K TOK · 126.7s",
        badge_color=ROSE_BG,
    ),
    Beat(
        beat_id="07_a03_after",
        scene_tag="SCENE 4 / 5 · AFTER (v2.0-optimized) — TASK A03",
        narration=(
            "In v2.0-optimized — with 97.3 percent payload trimming, an 800-token Qwen cap, and tool_choice auto fallback — "
            "A03 passed in one step and 2,994 tokens, eliminating all API crashes."
        ),
        subtitle="AFTER (v2.0-optimized · Trace 46e81967): 1 step, 2,994 tok (-85.4%), 12.7s (-90.0%) -> PASS · All 3 API crash classes = 0/56.",
        kind="screenshot",
        img_name="raw/07b_trace_a03_v2.png",
        header_title="AFTER (v2.0-optimized) · Task A03 Single-Step Pass",
        header_badge="-85.4% TOK · -90.0% TIME",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="08_monitor",
        scene_tag="SCENE 4 / 5 · PRODUCTION GUARDRAIL — SENTRY SPANS MONITOR",
        narration=(
            "A 5-minute aggregate token-burst monitor in Sentry alerts above 6,000 and 10,000 tokens — "
            "and auto-resolved incidents N and Q via email."
        ),
        subtitle="Sentry Spans Monitor (11258536): 5-min aggregate token-burst alarm (Medium >6K, High >10K) · Auto-resolved incidents N & Q.",
        kind="screenshot",
        img_name="09_sentry_alert_monitor.png",
        header_title="Production Guardrail · 5-Min Aggregate Token-Burst Monitor",
        header_badge="MEDIUM >6K · HIGH >10K",
        badge_color=ROSE_BG,
    ),
    Beat(
        beat_id="09_reversal_120b_seq",
        scene_tag='SCENE 4 / 5 · "30% FEWER STEPS" ON TRIAL — SEQUENTIAL 120B',
        narration=(
            "Across 24 controlled same-model V2 pairs on gpt-oss-120b, ToolCallingAgent walks a 5-step sequential staircase "
            "with a 16-second retry backoff visible in Sentry — so CodeAgent wins by 56 percent fewer steps, p equals 0.001."
        ),
        subtitle="gpt-oss-120b B05 (28caf626): 5 sequential steps, 14,201 tok, ~16s retry backoff -> CodeAgent wins -56.1% steps (p=0.001).",
        kind="screenshot",
        img_name="raw/12a_trace_120b_b05_tool.png",
        header_title='Same-Model V2 Trial · gpt-oss-120b Sequential Staircase (B05)',
        header_badge="CODEAGENT: -56.1% STEPS · p=0.001",
        badge_color=AMBER_BG,
    ),
    Beat(
        beat_id="10_reversal_qwen_par",
        scene_tag='SCENE 4 / 5 · "30% FEWER STEPS" REVERSES — PARALLEL QWEN 3.8',
        narration=(
            "On qwen 3.8 27b, Sentry shows four parallel PyPI calls in Step 1, finishing in 2.83 seconds. "
            "With 2.5x tool fan-out and 2.6x less output, ToolCallingAgent beats CodeAgent by 18.9 percent fewer tokens, p equals 0.0215."
        ),
        subtitle="qwen3.8-27b B02 (b69c0550): 4 concurrent PyPI tools in Step 1 (2.83s, 6,139 tok) -> ToolCalling beats CodeAgent (p=0.0215).",
        kind="screenshot",
        img_name="raw/12b_trace_qwen_b02_parallel.png",
        header_title="Same-Model V2 Reversal · qwen3.8-27b 4-Way Parallel Fan-Out",
        header_badge="4 PARALLEL TOOLS · 2.83s · p=0.0215",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="11_conversations",
        scene_tag="SCENE 5 / 5 · BONUS — MULTI-TURN CONVERSATIONS",
        narration=(
            "Binding gen_ai.conversation.id groups multi-turn memory inside Sentry Conversations — "
            "unifying all three passing turns of thread D02."
        ),
        subtitle="Sentry Conversations (v1.0-baseline-D02-code-52036799): 3 turns unified — 7 LLM calls, 34K tokens, 3/3 PASS.",
        kind="screenshot",
        img_name="08_sentry_conversations_d02.png",
        header_title="Bonus · Multi-Turn Sentry Conversations Timeline (D02 · 3/3 PASS)",
        header_badge="3 TURNS · 7 LLM CALLS",
        badge_color=PURPLE,
    ),
    Beat(
        beat_id="12_live_workbench",
        scene_tag="SCENE 5 / 5 · LIVE FASTAPI WEB DEMO — REAL EXECUTION",
        narration=(
            "Watch the FastAPI workbench run Task B01 live: AdaptiveRouter picks CodeAgent V2, "
            "queries five live PyPI endpoints, passes in seconds, and returns a clickable Sentry Trace ID."
        ),
        subtitle="LIVE DEMO · Running Task B01 real-time -> AdaptiveRouter (CodeAgent V2) -> 5 live PyPI calls -> Pass + Sentry Trace ID.",
        kind="video_clip",
        clip_path="docs/live_clip.mp4",
        header_title="Live FastAPI Web Demo · Real-Time Execution & Sentry Trace",
        header_badge="LIVE RECORDING · ZERO MOCKS",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="13_web_analytics",
        scene_tag="SCENE 5 / 5 · LIVE FASTAPI WEB DEMO — ANALYTICS",
        narration=(
            "Tab 2 reads our real JSONL checkpoints directly — charting all 133 clean turns from 22.1 percent pass in V1 to 75.0 percent in V2."
        ),
        subtitle="FastAPI Web Demo · Tab 2: Benchmark Analytics reading real checkpoints — 22.1% (17/77) -> 75.0% (42/56, +52.9pp).",
        kind="screenshot",
        img_name="raw/10b_web_analytics.png",
        header_title="Interactive FastAPI Web Demo · Tab 2: Benchmark Analytics",
        header_badge="22.1% -> 75.0% PASS (+52.9pp)",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="14_verdict",
        scene_tag="SCENE 5 / 5 · VERDICT & OPEN SOURCE",
        narration=(
            "Across 44 matched pairs, V2 lifted pass rate to 77.3 percent, cut wasted tokens to 18.3 percent, and reduced estimated cost per pass by 55.8 percent. "
            "The 30 percent fewer steps claim holds on sequential 120b, but reverses on parallel Qwen 3.8. "
            "sentry-smolagents v0.2.0 is MIT open source on GitHub."
        ),
        subtitle="44 Matched Pairs: 22.7% -> 77.3% · Wasted 62.6% -> 18.3% · Est. $/PASS -55.8% · github.com/diepr33r/sentry-smolagents (v0.2.0).",
        kind="verdict",
    ),
]


async def synthesize_voice(text: str, out_mp3: Path, retries: int = 8) -> None:
    import hashlib
    cache_dir = Path(tempfile.gettempdir()) / "sentry_tts_cache_v22"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{VOICE}|{VOICE_RATE}|{text}".encode("utf-8")).hexdigest()[:16]
    cached = cache_dir / f"{key}.mp3"
    if cached.exists() and cached.stat().st_size > 1000:
        out_mp3.write_bytes(cached.read_bytes())
        return

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            comm = edge_tts.Communicate(
                text,
                voice=VOICE,
                rate=VOICE_RATE,
                connect_timeout=8,
                receive_timeout=10,
            )
            await asyncio.wait_for(comm.save(str(out_mp3)), timeout=15.0)
            if out_mp3.exists() and out_mp3.stat().st_size > 1000:
                cached.write_bytes(out_mp3.read_bytes())
                return
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                await asyncio.sleep(1.0 + 0.5 * attempt)
    if last_exc is not None:
        raise last_exc


async def synthesize_all_beats(beats: list[Beat], tmp_dir: Path) -> None:
    sem = asyncio.Semaphore(3)

    async def _one(b: Beat) -> None:
        async with sem:
            out_p = tmp_dir / f"{b.beat_id}.mp3"
            await synthesize_voice(b.narration, out_p)
            print(f"[TTS OK] {b.beat_id} ({out_p.stat().st_size:,} B)", flush=True)

    await asyncio.gather(*(_one(b) for b in beats))


def probe_duration(ffmpeg_exe: str, media_path: Path) -> float:
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"Duration:\s+(\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not parse duration from ffmpeg output for {media_path}")
    h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return h * 3600 + m * 60 + s


def build_video(screenshots_dir: Path, out_mp4: Path) -> tuple[float, int, float]:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    live_start_sec = 0.0

    with tempfile.TemporaryDirectory(prefix="sentry_demo_vid_") as tmp:
        tmp_dir = Path(tmp)
        segment_paths: list[Path] = []
        total_beats = len(BEATS)
        elapsed = 0.0

        print("Synthesizing narration audio concurrently (3 workers)...", flush=True)
        asyncio.run(synthesize_all_beats(BEATS, tmp_dir))

        for idx, beat in enumerate(BEATS):
            progress = (idx + 1) / total_beats
            slide_png = tmp_dir / f"{beat.beat_id}.png"
            audio_mp3 = tmp_dir / f"{beat.beat_id}.mp3"
            seg_mp4 = tmp_dir / f"{beat.beat_id}.mp4"

            audio_dur = probe_duration(ffmpeg, audio_mp3)
            seg_dur = audio_dur + 0.40

            if beat.kind == "video_clip":
                live_start_sec = elapsed
                clip_file = Path(beat.clip_path)
                if not clip_file.exists():
                    raise FileNotFoundError(f"Missing live video clip for beat {beat.beat_id}: {clip_file}")
                im, px, py, vw, vh = render_video_frame_bg(
                    beat.header_title,
                    beat.header_badge,
                    beat.badge_color,
                    beat.subtitle,
                    beat.scene_tag,
                    progress,
                )
                im.save(slide_png, format="PNG")
                clip_dur = probe_duration(ffmpeg, clip_file)
                pts_factor = seg_dur / max(0.5, clip_dur)
                fade_out = max(0.35, seg_dur - 0.30)
                fc = (
                    f"[1:v]setpts=PTS*{pts_factor:.5f},fps={FPS},scale={vw}:{vh}:flags=lanczos[clip];"
                    f"[0:v][clip]overlay={px}:{py}:shortest=1,"
                    f"fade=t=in:st=0:d=0.30,fade=t=out:st={fade_out:.2f}:d=0.30[vout]"
                )
                cmd = [
                    ffmpeg,
                    "-y",
                    "-loop", "1",
                    "-framerate", str(FPS),
                    "-i", str(slide_png),
                    "-i", str(clip_file),
                    "-i", str(audio_mp3),
                    "-filter_complex", fc,
                    "-map", "[vout]",
                    "-map", "2:a",
                    "-af", "apad=pad_dur=0.40",
                    "-t", f"{seg_dur:.3f}",
                    "-c:v", "libx264",
                    "-profile:v", "high",
                    "-level:v", "4.1",
                    "-preset", "medium",
                    "-crf", "15",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-ar", "44100",
                    "-ac", "2",
                    str(seg_mp4),
                ]
            else:
                if beat.kind == "title":
                    im = render_title_slide(beat.subtitle, progress)
                elif beat.kind == "verdict":
                    im = render_verdict_end_slide(beat.subtitle, progress)
                else:
                    im = render_screenshot_slide(
                        screenshots_dir / beat.img_name,
                        beat.header_title,
                        beat.header_badge,
                        beat.badge_color,
                        beat.subtitle,
                        beat.scene_tag,
                        progress,
                    )
                im.save(slide_png, format="PNG")

                vf = (
                    f"fade=t=in:st=0:d=0.30,"
                    f"fade=t=out:st={max(0.35, seg_dur - 0.30):.2f}:d=0.30"
                )
                cmd = [
                    ffmpeg,
                    "-y",
                    "-loop", "1",
                    "-framerate", str(FPS),
                    "-i", str(slide_png),
                    "-i", str(audio_mp3),
                    "-vf", vf,
                    "-af", "apad=pad_dur=0.40",
                    "-t", f"{seg_dur:.3f}",
                    "-c:v", "libx264",
                    "-profile:v", "high",
                    "-level:v", "4.1",
                    "-preset", "medium",
                    "-tune", "stillimage",
                    "-crf", "15",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-ar", "44100",
                    "-ac", "2",
                    str(seg_mp4),
                ]
            subprocess.run(cmd, check=True, capture_output=True)
            segment_paths.append(seg_mp4)
            print(f"[BEAT {idx + 1:02d}/{total_beats}] {beat.beat_id:24s} start={elapsed:6.2f}s dur={seg_dur:5.2f}s", flush=True)
            elapsed += seg_dur

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in segment_paths) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_list),
                "-c", "copy",
                "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
        )

    final_dur = probe_duration(ffmpeg, out_mp4)
    size_bytes = out_mp4.stat().st_size
    print(f"\nLIVE_CLIP_START_SEC={int(round(live_start_sec))}")
    print(f"Built {out_mp4} -> duration={final_dur:.2f}s, size={size_bytes / (1024 * 1024):.2f} MB")
    return final_dur, size_bytes, live_start_sec


if __name__ == "__main__":
    build_video(Path("docs/screenshots"), Path("docs/demo_video.mp4"))
