"""Compose crisp Sentry-themed Before/After comparison screenshots and normalize final PNGs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BG_COLOR = (19, 15, 30)          # #130f1e Sentry dark canvas
CARD_BG = (29, 23, 48)           # #1d1730
BORDER_COLOR = (70, 56, 112)     # #463870
TEXT_MAIN = (243, 240, 255)      # #f3f0ff
TEXT_MUTED = (172, 160, 206)     # #aca0ce
ROSE_BG = (159, 18, 57)          # #9f1239
ROSE_TEXT = (255, 228, 230)
EMERALD_BG = (6, 95, 70)         # #065f46
EMERALD_TEXT = (209, 250, 229)
AMBER_BG = (146, 64, 14)         # #92400e
AMBER_TEXT = (254, 243, 199)
PURPLE_ACCENT = (117, 83, 255)   # #7553ff


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def blur_regions(img: Image.Image, boxes: Iterable[tuple[int, int, int, int]]) -> Image.Image:
    """Optionally blur specific (x1, y1, x2, y2) regions if personal PII appears."""
    out = img.copy()
    for x1, y1, x2, y2 in boxes:
        crop = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=10))
        out.paste(crop, (x1, y1))
    return out


def compose_side_by_side(
    left_path: Path,
    right_path: Path,
    out_path: Path,
    *,
    title: str,
    subtitle: str,
    left_badge: str,
    left_caption: str,
    left_colors: tuple[tuple[int, int, int], tuple[int, int, int]],
    right_badge: str,
    right_caption: str,
    right_colors: tuple[tuple[int, int, int], tuple[int, int, int]],
    panel_width: int = 1040,
) -> tuple[int, int]:
    """Place two screenshots cleanly side-by-side on a Sentry dark canvas with legible headers."""
    left_img = Image.open(left_path).convert("RGB")
    right_img = Image.open(right_path).convert("RGB")

    def _fit(im: Image.Image, target_w: int) -> Image.Image:
        ratio = target_w / im.width
        return im.resize((target_w, int(round(im.height * ratio))), Image.Resampling.LANCZOS)

    left_fit = _fit(left_img, panel_width)
    right_fit = _fit(right_img, panel_width)
    panel_h = max(left_fit.height, right_fit.height)

    pad = 36
    gap = 28
    top_banner_h = 98
    card_header_h = 74
    card_pad = 14

    canvas_w = pad * 2 + (panel_width + card_pad * 2) * 2 + gap
    canvas_h = top_banner_h + card_header_h + panel_h + card_pad * 2 + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(34, bold=True)
    f_sub = load_font(20, bold=False)
    f_badge = load_font(20, bold=True)
    f_cap = load_font(20, bold=False)

    # Top title accent bar + title
    draw.rounded_rectangle((pad, 24, pad + 8, 84), radius=4, fill=PURPLE_ACCENT)
    draw.text((pad + 22, 20), title, font=f_title, fill=TEXT_MAIN)
    draw.text((pad + 22, 62), subtitle, font=f_sub, fill=TEXT_MUTED)

    panels = [
        (pad, left_fit, left_badge, left_caption, left_colors),
        (pad + (panel_width + card_pad * 2) + gap, right_fit, right_badge, right_caption, right_colors),
    ]

    for x0, img, badge_text, cap_text, (b_bg, b_fg) in panels:
        card_w = panel_width + card_pad * 2
        card_y0 = top_banner_h
        card_y1 = canvas_h - pad
        draw.rounded_rectangle(
            (x0, card_y0, x0 + card_w, card_y1),
            radius=16,
            fill=CARD_BG,
            outline=BORDER_COLOR,
            width=2,
        )

        # Header pill badge
        bx0 = x0 + card_pad
        by0 = card_y0 + 16
        bbox = draw.textbbox((0, 0), badge_text, font=f_badge)
        bw = (bbox[2] - bbox[0]) + 28
        bh = 38
        draw.rounded_rectangle((bx0, by0, bx0 + bw, by0 + bh), radius=10, fill=b_bg)
        draw.text((bx0 + 14, by0 + 6), badge_text, font=f_badge, fill=b_fg)

        # Metric summary caption next to badge
        draw.text((bx0 + bw + 16, by0 + 7), cap_text, font=f_cap, fill=TEXT_MAIN)

        # Screenshot frame
        iy0 = card_y0 + card_header_h
        canvas.paste(img, (x0 + card_pad, iy0))
        draw.rectangle(
            (x0 + card_pad, iy0, x0 + card_pad + img.width, iy0 + img.height),
            outline=BORDER_COLOR,
            width=1,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return canvas.size


def compose_all(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    direct_map = {
        "01_overview.png": "01_sentry_ai_agents_overview.png",
        "02_models.png": "02_sentry_models_details.png",
        "03_tools.png": "03_sentry_tools_details.png",
        "04_trace_b01.png": "04_trace_b01_codeagent_waterfall.png",
        "06_issue_interp.png": "06_sentry_issue_interpreter_error.png",
        "08_conversations_d02.png": "08_sentry_conversations_d02.png",
        "09_monitor.png": "09_sentry_alert_monitor.png",
        "10b_web_analytics.png": "10b_web_demo_analytics.png",
    }

    for src_name, dst_name in direct_map.items():
        src = raw_dir / src_name
        if src.exists():
            im = Image.open(src).convert("RGB")
            dst = out_dir / dst_name
            im.save(dst, format="PNG", optimize=True)
            print(f"[COPY] {src_name} -> {dst_name} ({im.width}x{im.height}, {dst.stat().st_size // 1024} KB)")

    # 05: Side-by-side V1 Failures (C02 retry spiral vs B01 HTTP 413 payload bloat)
    s5a = raw_dir / "05a_trace_c02_v1.png"
    s5b = raw_dir / "05b_trace_b01_20b_v1.png"
    if s5a.exists() and s5b.exists():
        w, h = compose_side_by_side(
            s5a,
            s5b,
            out_dir / "05_trace_v1_failures_side_by_side.png",
            title="v1.0-baseline Failures Caught in Sentry Trace Explorer",
            subtitle="Real unoptimized runs exposing retry-spiral token burn (left) and raw-JSON HTTP 413 crashes (right)",
            left_badge="C02 · RETRY SPIRAL",
            left_caption="6 steps · 30,232 tokens · 97.8s · AgentParsingError",
            left_colors=(AMBER_BG, AMBER_TEXT),
            right_badge="B01 · HTTP 413 BLOAT",
            right_caption="4 steps · 16,071 tokens · 111.0s · Request Too Large",
            right_colors=(ROSE_BG, ROSE_TEXT),
        )
        kb = (out_dir / "05_trace_v1_failures_side_by_side.png").stat().st_size // 1024
        print(f"[COMPOSE] 05_trace_v1_failures_side_by_side.png ({w}x{h}, {kb} KB)")
    elif s5a.exists():
        im = Image.open(s5a).convert("RGB")
        dst = out_dir / "05_trace_v1_failures_side_by_side.png"
        im.save(dst, format="PNG", optimize=True)
        print(f"[SINGLE] 05_trace_v1_failures_side_by_side.png ({im.width}x{im.height})")

    # 07: Side-by-side A03 V1 vs V2 Before/After
    s7a = raw_dir / "07a_trace_a03_v1.png"
    s7b = raw_dir / "07b_trace_a03_v2.png"
    if s7a.exists() and s7b.exists():
        w, h = compose_side_by_side(
            s7a,
            s7b,
            out_dir / "07_trace_a03_v1_vs_v2.png",
            title="Before vs After · Task A03 (openai/gpt-oss-120b CodeAgent)",
            subtitle="Sentry Trace Comparison: 8b598cba (v1.0-baseline) vs 46e81967 (v2.0-optimized)",
            left_badge="V1 BASELINE · FAIL",
            left_caption="7 steps · 20,476 tokens · 126.7s · Max Steps",
            left_colors=(ROSE_BG, ROSE_TEXT),
            right_badge="V2 OPTIMIZED · PASS",
            right_caption="1 step · 2,994 tokens (-85.4%) · 12.7s (-90.0%)",
            right_colors=(EMERALD_BG, EMERALD_TEXT),
        )
        kb = (out_dir / "07_trace_a03_v1_vs_v2.png").stat().st_size // 1024
        print(f"[COMPOSE] 07_trace_a03_v1_vs_v2.png ({w}x{h}, {kb} KB)")

    # 10: Side-by-side Live Playground + Benchmark Analytics Web Demo UI
    s10a = raw_dir / "10_web_playground.png"
    s10b = raw_dir / "10b_web_analytics.png"
    if s10a.exists() and s10b.exists():
        w, h = compose_side_by_side(
            s10a,
            s10b,
            out_dir / "10_web_demo_ui.png",
            title="Live FastAPI Web Demo UI · Sentry x smolagents",
            subtitle="One-command local server (http://127.0.0.1:8000) — zero mocks, real Sentry trace links & live CSV/JSONL analytics",
            left_badge="TAB 1 · LIVE PLAYGROUND",
            left_caption="Hero tasks · V1 vs V2 side-by-side · Open in Sentry links",
            left_colors=(PURPLE_ACCENT, TEXT_MAIN),
            right_badge="TAB 2 · ANALYTICS",
            right_caption="Real v1.0-baseline (22.1%, 77t) vs v2.0-optimized (75.0%, 56t)",
            right_colors=(EMERALD_BG, EMERALD_TEXT),
        )
        kb = (out_dir / "10_web_demo_ui.png").stat().st_size // 1024
        print(f"[COMPOSE] 10_web_demo_ui.png ({w}x{h}, {kb} KB)")
    elif s10a.exists():
        im = Image.open(s10a).convert("RGB")
        dst = out_dir / "10_web_demo_ui.png"
        im.save(dst, format="PNG", optimize=True)
        print(f"[SINGLE] 10_web_demo_ui.png ({im.width}x{im.height})")

    # 11: Side-by-side Sentry AI Agents Overview filtered by Release v1.0-baseline vs v2.0-optimized
    s11a = raw_dir / "11a_sentry_v1_release.png"
    s11b = raw_dir / "11b_sentry_v2_release.png"
    if s11a.exists() and s11b.exists():
        w, h = compose_side_by_side(
            s11a,
            s11b,
            out_dir / "11_sentry_releases_v1_vs_v2.png",
            title="In-Sentry Release Comparison · v1.0-baseline vs v2.0-optimized (7D)",
            subtitle="AI Agents Overview filtered by Release inside quangdiep.sentry.io — more tool calls in fewer LLM calls & half the peak duration",
            left_badge="v1.0-baseline",
            left_caption="185 LLM calls · 218 tools · Peak P95 ~2.8min · 22.1% pass",
            left_colors=(ROSE_BG, ROSE_TEXT),
            right_badge="v2.0-optimized",
            right_caption="175 LLM calls · 255 tools · Peak P95 ~1.3min/48s · 75.0% pass",
            right_colors=(EMERALD_BG, EMERALD_TEXT),
        )
        kb = (out_dir / "11_sentry_releases_v1_vs_v2.png").stat().st_size // 1024
        print(f"[COMPOSE] 11_sentry_releases_v1_vs_v2.png ({w}x{h}, {kb} KB)")

    # 12: Side-by-side Same-Model V2 Waterfall showing Sequential (120b) vs Parallel (Qwen) ToolCallingAgent
    s12a = raw_dir / "12a_trace_120b_b05_tool.png"
    s12b = raw_dir / "12b_trace_qwen_b02_parallel.png"
    if s12a.exists() and s12b.exists():
        w, h = compose_side_by_side(
            s12a,
            s12b,
            out_dir / "12_trace_same_model_v2_reversal.png",
            title="Why '~30% Fewer Tokens' Flips by Model: Sequential vs Parallel Tool Calls",
            subtitle="V2 ToolCallingAgent traces in Sentry — sequential staircase on gpt-oss-120b (left) vs 4 parallel tool spans on qwen3.8-27b (right)",
            left_badge="120B · SEQUENTIAL",
            left_caption="B05 · 5 steps · 14,201 tok · 27.3s (CodeAgent: 1 step / 3,409 tok)",
            left_colors=(AMBER_BG, AMBER_TEXT),
            right_badge="QWEN · PARALLEL",
            right_caption="B02 · 2 steps · 4 concurrent tools · 6,139 tok · 2.83s (beats CodeAgent)",
            right_colors=(EMERALD_BG, EMERALD_TEXT),
        )
        kb = (out_dir / "12_trace_same_model_v2_reversal.png").stat().st_size // 1024
        print(f"[COMPOSE] 12_trace_same_model_v2_reversal.png ({w}x{h}, {kb} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose and normalize Sentry & Web Demo screenshots.")
    parser.add_argument("--raw-dir", default="docs/screenshots/raw")
    parser.add_argument("--out-dir", default="docs/screenshots")
    args = parser.parse_args()
    compose_all(Path(args.raw_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
