"""Build a crisp 1080p narrated demo video (docs/demo_video.mp4) using Pillow + edge-tts + ffmpeg."""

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
VOICE = "en-US-AndrewMultilingualNeural"
VOICE_RATE = "+15%"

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
    """Dedicated non-overlapping bottom dock for crisp English subtitles + progress bar."""
    dock_y0 = 936
    draw.rectangle((0, dock_y0, WIDTH, HEIGHT), fill=SUB_BG)
    draw.line((0, dock_y0, WIDTH, dock_y0), fill=BORDER, width=2)
    # Subtle progress bar along top of subtitle dock
    draw.rectangle((0, dock_y0, int(WIDTH * max(0.02, min(1.0, progress))), dock_y0 + 4), fill=PURPLE)

    f_tag = font(18, bold=True)
    f_sub = font(26, bold=False)

    draw.text((48, dock_y0 + 18), scene_tag, font=f_tag, fill=PURPLE_LT)
    lines = wrap_text(draw, subtitle, f_sub, WIDTH - 120)[:2]
    y = dock_y0 + 50
    for ln in lines:
        draw.text((48, y), ln, font=f_sub, fill=TEXT)
        y += 38


def render_title_slide(subtitle: str, progress: float) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)

    # Top accent pill
    draw.rounded_rectangle((84, 72, 548, 118), radius=23, fill=(45, 31, 92), outline=PURPLE, width=2)
    draw.text((112, 82), "SENTRY AGENT TRACING CHALLENGE 2026", font=font(20, bold=True), fill=PURPLE_LT)

    draw.text((84, 152), "sentry-smolagents", font=font(78, bold=True), fill=TEXT)
    draw.text(
        (84, 248),
        "First-Class Sentry AI Agent Tracing for Hugging Face smolagents —",
        font=font(34, bold=False),
        fill=MUTED,
    )
    draw.text(
        (84, 294),
        "Putting the '30% Fewer Tokens' Claim on Trial Across 109 Live-API Turns",
        font=font(34, bold=True),
        fill=PURPLE_LT,
    )

    # 3-level architecture cards
    cards = [
        ("1. SmolagentsIntegration", "sentry-sdk 3.1.0 + smolagents 1.26.0", "3-level nested spans:\ninvoke_agent -> chat + python_interpreter -> tools\nZero duplicate gen_ai.chat spans", PURPLE),
        ("2. Zero-Mock Benchmark", "3 Groq Models · 5 Live APIs", "openai/gpt-oss-120b, qwen3.8-27b, gpt-oss-20b\nPyPI, npm, Open-Meteo, HN Firebase, Messy CSV\nDeterministic ground-truth evaluator", AMBER),
        ("3. Trace-Driven V2 Fixes", "Matched-Pair: 28.6% -> 82.1%", "PyPI payload -97.3% (5 APIs -87.0%)\n4 of 5 root causes eliminated (-100%)\nSentry Spans Metric Monitor + FastAPI Demo", EMERALD),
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
            draw.text((x0 + 28, yy), ln, font=font(22), fill=MUTED)
            yy += 42

    # Footer badge row
    draw.text((84, 796), "MIT Open Source  ·  22/22 pytest passing  ·  100% Real Sentry Traces", font=font(24, bold=True), fill=EMERALD)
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

    # Top bar (0..92)
    draw.rectangle((0, 0, WIDTH, 90), fill=(18, 14, 30))
    draw.line((0, 90, WIDTH, 90), fill=BORDER, width=2)
    draw.rounded_rectangle((42, 22, 50, 68), radius=4, fill=PURPLE)
    draw.text((66, 26), header_title, font=font(30, bold=True), fill=TEXT)

    # Right pill badge
    f_b = font(20, bold=True)
    bbox = draw.textbbox((0, 0), header_badge, font=f_b)
    bw = (bbox[2] - bbox[0]) + 32
    bx0 = WIDTH - 42 - bw
    draw.rounded_rectangle((bx0, 24, bx0 + bw, 66), radius=12, fill=badge_color)
    draw.text((bx0 + 16, 32), header_badge, font=f_b, fill=TEXT)

    # Main image stage (y: 108..920, max_w: 1848, max_h: 806)
    stage_x0, stage_y0 = 36, 106
    stage_w, stage_h = WIDTH - 72, 814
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


def render_verdict_end_slide(subtitle: str, progress: float) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)

    draw.rounded_rectangle((84, 62, 620, 108), radius=23, fill=EMERALD_BG, outline=EMERALD, width=2)
    draw.text((112, 72), "VERDICT · '30% FEWER TOKENS' ON TRIAL", font=font(20, bold=True), fill=(209, 250, 229))

    draw.text((84, 134), "Real Sentry Results: v1.0-baseline  ->  v2.0-optimized", font=font(48, bold=True), fill=TEXT)

    # Left: Metrics table card
    lx0, ly0, lw, lh = 84, 226, 980, 640
    draw.rounded_rectangle((lx0, ly0, lx0 + lw, ly0 + lh), radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((lx0 + 32, ly0 + 28), "Matched-Pair Improvements (28 Exact Pairs)", font=font(28, bold=True), fill=PURPLE_LT)

    rows = [
        ("Matched-Pair Pass Rate", "28.6% (8/28)", "82.1% (23/28)", "+53.5 pp", EMERALD),
        ("gpt-oss-120b CodeAgent", "50.0% · 9,447 tok", "85.7% · 7,107 tok", "-24.8% tok / -38.5% P50", EMERALD),
        ("qwen3.8-27b CodeAgent", "10.0% (9 OTPM err)", "90.0% (0 err)", "+80.0 pp", EMERALD),
        ("gpt-oss-20b Adaptive", "0.0% (HTTP 400/413)", "100.0% (4/4 PASS)", "Rescued 0% -> 100%", EMERALD),
        ("HTTP 429 / 413 / 400 Choice", "44 crashes in V1", "0 crashes in V2", "-100.0%", EMERALD),
        ("External API Payload (5 APIs)", "18,117 B raw", "2,369 B projected", "-87.0% (PyPI -97.3%)", EMERALD),
    ]
    ry = ly0 + 96
    for label, v1s, v2s, delta, col in rows:
        draw.line((lx0 + 28, ry - 12, lx0 + lw - 28, ry - 12), fill=(46, 36, 76), width=1)
        draw.text((lx0 + 32, ry), label, font=font(22, bold=True), fill=TEXT)
        draw.text((lx0 + 32, ry + 34), f"V1: {v1s}   ->   V2: {v2s}", font=font(20, mono=True), fill=MUTED)
        draw.text((lx0 + 685, ry + 14), delta, font=font(22, bold=True), fill=col)
        ry += 86

    # Right: Verdict & Repo card
    rx0, ry0, rw, rh = 1096, 226, 740, 640
    draw.rounded_rectangle((rx0, ry0, rx0 + rw, ry0 + rh), radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((rx0 + 32, ry0 + 28), "The '30% Fewer Tokens' Verdict", font=font(28, bold=True), fill=PURPLE_LT)

    verdicts = [
        ("Multi-Item Aggregation (B01-B06)", "CONFIRMED (~30-52% fewer tokens, 2-3x fewer steps).", EMERALD),
        ("Simple 1-Tool Lookups (A01-A06)", "BREAK-EVEN (~4,515 vs 4,543 tok). ToolCalling is simpler.", AMBER),
        ("Small Models (openai/gpt-oss-20b)", "REVERSES (CodeAgent 0%). AdaptiveRouter rescues to 100%.", ROSE),
    ]
    vy = ry0 + 96
    for vhead, vbody, vcol in verdicts:
        draw.rounded_rectangle((rx0 + 32, vy + 4, rx0 + 44, vy + 82), radius=5, fill=vcol)
        draw.text((rx0 + 62, vy), vhead, font=font(23, bold=True), fill=TEXT)
        lines = wrap_text(draw, vbody, font(20), rw - 104)
        yy = vy + 36
        for ln in lines:
            draw.text((rx0 + 62, yy), ln, font=font(20), fill=MUTED)
            yy += 28
        vy += 126

    # Bottom callout box inside right card
    draw.rounded_rectangle((rx0 + 32, ry0 + 492, rx0 + rw - 32, ry0 + 608), radius=14, fill=(38, 28, 74), outline=PURPLE, width=2)
    draw.text((rx0 + 54, ry0 + 510), "sentry-smolagents  ·  MIT License", font=font(25, bold=True), fill=TEXT)
    draw.text((rx0 + 54, ry0 + 552), "22/22 pytest passing  ·  Open-Source Integration & Demo", font=font(20), fill=PURPLE_LT)

    draw_subtitle_dock(draw, subtitle, "SCENE 5 / 5 · VERDICT & OPEN SOURCE", progress)
    return im


@dataclass
class Beat:
    beat_id: str
    scene_tag: str
    narration: str
    subtitle: str
    kind: str  # "title" | "screenshot" | "verdict"
    img_name: str = ""
    header_title: str = ""
    header_badge: str = ""
    badge_color: tuple[int, int, int] = PURPLE


BEATS: list[Beat] = [
    Beat(
        beat_id="01_intro",
        scene_tag="SCENE 1 / 5 · THE GAP & ARCHITECTURE",
        narration=(
            "Hugging Face smolagents claims CodeAgent uses thirty percent fewer tokens than JSON tool calling. "
            "Because sentry-sdk had no native smolagents integration, I built sentry-smolagents — emitting full three-level nested spans with zero duplicate chat calls — "
            "and benchmarked three open-weight Groq models on five live, zero-mock APIs."
        ),
        subtitle="Built sentry-smolagents (3-level nested gen_ai.* spans, zero duplicate gen_ai.chat) and benchmarked 3 Groq models on 5 live APIs.",
        kind="title",
    ),
    Beat(
        beat_id="02_overview",
        scene_tag="SCENE 2 / 5 · SENTRY AI AGENTS DASHBOARDS",
        narration=(
            "Sentry's AI Agents Overview immediately revealed latency, token volume, and cost across every run — "
            "tracking 317 LLM calls, 746,400 total tokens, and 432 tool calls live."
        ),
        subtitle="Sentry AI Agents Overview: 317 LLM calls, 746,400 tokens, and 432 tool calls traced live across 3 open-weight models.",
        kind="screenshot",
        img_name="01_sentry_ai_agents_overview.png",
        header_title="Sentry AI Agents Overview · Live Production Telemetry",
        header_badge="746K TOKENS · 432 TOOLS",
        badge_color=PURPLE,
    ),
    Beat(
        beat_id="03_models",
        scene_tag="SCENE 2 / 5 · MODEL COST, CACHED & REASONING TOKENS",
        narration=(
            "Model Details separated cached inputs and reasoning tokens across gpt-oss-120b, qwen 3.8 27b, and gpt-oss-20b, "
            "exposing why baseline runs burned budget even when failing."
        ),
        subtitle="Model Details breaks down Estimated Cost ($0.263), Cached Input Tokens (150K), and Reasoning Tokens across all 3 models.",
        kind="screenshot",
        img_name="02_sentry_models_details.png",
        header_title="Sentry AI Agents Model Details · Cost & Token Breakdown",
        header_badge="$0.263 COST · 150K CACHED",
        badge_color=PURPLE,
    ),
    Beat(
        beat_id="04_waterfall_b01",
        scene_tag="SCENE 2 / 5 · 3-LEVEL NESTED CODEAGENT WATERFALL",
        narration=(
            "On task B01, Sentry's nested waterfall shows CodeAgent's superpower: "
            "five live PyPI calls executed inside one python_interpreter span — finishing in one step, 15.4 seconds, and 3,197 tokens."
        ),
        subtitle="Task B01 (fe91c620): 1 step, 5 nested PyPI API calls inside python_interpreter, 3,197 tokens, 15.42s — PASS.",
        kind="screenshot",
        img_name="04_trace_b01_codeagent_waterfall.png",
        header_title="3-Level Nested Span Tree · CodeAgent on Task B01",
        header_badge="1 STEP · 3,197 TOK · PASS",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="05_v1_failures",
        scene_tag="SCENE 3 / 5 · WHAT WENT WRONG IN V1 BASELINE",
        narration=(
            "Yet 65 percent of v1.0-baseline runs crashed. Sentry pinpointed five root causes: "
            "30,000-token retry spirals like C02 on the left, raw PyPI JSON causing HTTP 413 crashes on the right, "
            "Qwen's 1,000 output-token cap, and tool_choice mismatches."
        ),
        subtitle="V1 failures exposed in Sentry: C02 burned 30,232 tokens in 6 steps; B01 crashed HTTP 413 from 7.6 KB raw PyPI JSON.",
        kind="screenshot",
        img_name="05_trace_v1_failures_side_by_side.png",
        header_title="v1.0-baseline Root Causes · Retry Spirals & HTTP 413 Payload Bloat",
        header_badge="64.9% V1 CRASH RATE",
        badge_color=ROSE_BG,
    ),
    Beat(
        beat_id="06_issue_and_monitor",
        scene_tag="SCENE 3 / 5 · SENTRY ISSUES & SPANS METRIC MONITOR",
        narration=(
            "Sandbox errors linked directly to Issue SENTRY-SMOLAGENTS-3, "
            "and I added a Sentry Spans Metric Monitor alerting whenever chat tokens exceed 6,000 Medium or 10,000 High Priority."
        ),
        subtitle="Sentry Spans Metric Monitor ('Smolagents AI Token & Retry Guard'): Medium > 6,000 · High > 10,000 · Resolve <= 6,000.",
        kind="screenshot",
        img_name="09_sentry_alert_monitor.png",
        header_title="Production Guardrail · Sentry Spans Metric Monitor (11258536)",
        header_badge="MEDIUM >6K · HIGH >10K",
        badge_color=ROSE_BG,
    ),
    Beat(
        beat_id="07_before_after_a03",
        scene_tag="SCENE 4 / 5 · V2 OPTIMIZED BEFORE VS AFTER",
        narration=(
            "In v2.0-optimized, five targeted fixes — including 97.3 percent PyPI payload projection, an 800-token Qwen cap, and tool_choice auto fallback — transformed performance. "
            "Task A03 dropped from 20,476 tokens and 2 minutes failing, to one step, 2,994 tokens, and 12.7 seconds passing."
        ),
        subtitle="Task A03 Before vs After: 7 steps / 20,476 tok / 126.7s FAIL  ->  1 step / 2,994 tok (-85.4%) / 12.7s (-90.0%) PASS.",
        kind="screenshot",
        img_name="07_trace_a03_v1_vs_v2.png",
        header_title="Before vs After · Task A03 (v1.0-baseline vs v2.0-optimized)",
        header_badge="-85.4% TOK · -90.0% TIME",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="08_conversations",
        scene_tag="SCENE 4 / 5 · MULTI-TURN CONVERSATIONS IN SENTRY",
        narration=(
            "Using gen_ai.conversation.id, Sentry Conversations groups multi-turn memory workflows cleanly — "
            "here showing all three turns of D02 in one unified timeline with 3 out of 3 passes."
        ),
        subtitle="Sentry Conversations (v1.0-baseline-D02-code-52036799): 3 turns unified — 7 LLM calls, 34K tokens, $0.0152, 3/3 PASS.",
        kind="screenshot",
        img_name="08_sentry_conversations_d02.png",
        header_title="Bonus · Multi-Turn Sentry Conversations Timeline (D02 · 3/3 PASS)",
        header_badge="3 TURNS · 7 LLM CALLS",
        badge_color=PURPLE,
    ),
    Beat(
        beat_id="09_web_demo",
        scene_tag="SCENE 5 / 5 · LIVE FASTAPI WEB DEMO & ANALYTICS",
        narration=(
            "Our FastAPI Web Demo pairs a Live Playground with direct Open-in-Sentry links "
            "and a Benchmark Analytics tab reading live CSV checkpoints — jumping from 22.1 percent in V1 to 84.4 percent in V2."
        ),
        subtitle="FastAPI Web Demo UI: Live Playground with Open-in-Sentry links + real CSV/JSONL Analytics (22.1% -> 84.4% overall).",
        kind="screenshot",
        img_name="10_web_demo_ui.png",
        header_title="Interactive FastAPI Web Demo UI · Playground & Real Analytics",
        header_badge="22.1% -> 84.4% PASS",
        badge_color=EMERALD_BG,
    ),
    Beat(
        beat_id="10_verdict",
        scene_tag="SCENE 5 / 5 · VERDICT & OPEN SOURCE",
        narration=(
            "The verdict: 30 percent fewer tokens holds on multi-item aggregation, breaks even on simple lookups, "
            "and reverses on small 20-billion models where AdaptiveRouter rescued pass rate from zero to 100 percent. "
            "All code and 22 passing tests are MIT open source. Thanks for watching!"
        ),
        subtitle="Matched-Pair: 28.6% -> 82.1% (+53.5pp) · 4/5 root causes -> 0 · MIT Open Source · 22/22 pytest passing.",
        kind="verdict",
    ),
]


async def synthesize_voice(text: str, out_mp3: Path, retries: int = 3) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            comm = edge_tts.Communicate(text, voice=VOICE, rate=VOICE_RATE)
            await comm.save(str(out_mp3))
            return
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                await asyncio.sleep(2.0 * attempt)
    if last_exc is not None:
        raise last_exc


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


def build_video(screenshots_dir: Path, out_mp4: Path) -> tuple[float, int]:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sentry_demo_vid_") as tmp:
        tmp_dir = Path(tmp)
        segment_paths: list[Path] = []
        total_beats = len(BEATS)

        for idx, beat in enumerate(BEATS):
            progress = (idx + 1) / total_beats
            slide_png = tmp_dir / f"{beat.beat_id}.png"
            audio_mp3 = tmp_dir / f"{beat.beat_id}.mp3"
            seg_mp4 = tmp_dir / f"{beat.beat_id}.mp4"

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

            asyncio.run(synthesize_voice(beat.narration, audio_mp3))
            audio_dur = probe_duration(ffmpeg, audio_mp3)
            seg_dur = audio_dur + 0.55  # brief breathing pause between slides
            n_frames = max(24, int(round(seg_dur * FPS)))

            # Pixel-locked native 1920x1080 (zero zoompan jitter, zero double-resampling blur)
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
                "-af", "apad=pad_dur=0.55",
                "-t", f"{seg_dur:.3f}",
                "-c:v", "libx264",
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
            print(f"[BEAT {idx + 1}/{total_beats}] {beat.beat_id} -> {seg_dur:.2f}s")

        # Concatenate all segments cleanly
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
    print(f"\nBuilt {out_mp4} -> duration={final_dur:.2f}s, size={size_bytes / (1024 * 1024):.2f} MB")
    return final_dur, size_bytes


if __name__ == "__main__":
    build_video(Path("docs/screenshots"), Path("docs/demo_video.mp4"))
