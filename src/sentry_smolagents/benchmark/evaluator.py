"""Deterministic, objective evaluator for all 40 benchmark turns (zero LLM-as-a-judge)."""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tools import (
    DATA_CSV_PATH,
    fetch_hn_item_raw,
    fetch_hn_top_stories_raw,
    fetch_npm_raw,
    fetch_pypi_raw,
    fetch_weather_raw,
    load_oss_audit_rows,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Deterministic grading outcome for a single benchmark turn."""

    passed: bool
    score: float
    reason: str
    expected: dict[str, Any] = field(default_factory=dict)


class GroundTruthCache:
    """In-session cache of live API ground truth to avoid redundant external requests."""

    def __init__(self, *, csv_path: Path = DATA_CSV_PATH, hn_ttl_sec: float = 90.0) -> None:
        self.csv_path = csv_path
        self.hn_ttl_sec = hn_ttl_sec
        self._pypi: dict[str, dict[str, Any]] = {}
        self._npm: dict[str, dict[str, Any]] = {}
        self._weather: dict[tuple[float, float, int], dict[str, Any]] = {}
        self._hn_item: dict[int, dict[str, Any]] = {}
        self._hn_top: dict[int, tuple[float, dict[str, Any]]] = {}

    def pypi(self, package: str) -> dict[str, Any]:
        key = package.strip().lower()
        if key not in self._pypi:
            self._pypi[key] = fetch_pypi_raw(package)
        return self._pypi[key]

    def npm(self, package: str) -> dict[str, Any]:
        key = package.strip().lower()
        if key not in self._npm:
            self._npm[key] = fetch_npm_raw(package)
        return self._npm[key]

    def weather(self, latitude: float, longitude: float, days: int) -> dict[str, Any]:
        key = (round(float(latitude), 4), round(float(longitude), 4), int(days))
        if key not in self._weather:
            self._weather[key] = fetch_weather_raw(latitude, longitude, days)
        return self._weather[key]

    def hn_item(self, item_id: int) -> dict[str, Any]:
        iid = int(item_id)
        if iid not in self._hn_item:
            self._hn_item[iid] = fetch_hn_item_raw(iid)
        return self._hn_item[iid]

    def hn_top(self, limit: int) -> dict[str, Any]:
        lim = int(limit)
        now = time.monotonic()
        cached = self._hn_top.get(lim)
        if cached is not None and (now - cached[0]) < self.hn_ttl_sec:
            return cached[1]
        data = fetch_hn_top_stories_raw(lim)
        self._hn_top[lim] = (now, data)
        return data

    def csv_rows(self, category: str = "") -> list[dict[str, str]]:
        return load_oss_audit_rows(category, csv_path=self.csv_path)


_MISSING_TOKENS = {"", "n/a", "na", "null", "none", "-"}
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?:([kKmMbB])(?![A-Za-z]))?")


def parse_messy_number(raw: str | None) -> float | None:
    """Parse integers, comma-separated numbers, and 'k'/'M' suffixes; return None for N/A or empty."""
    if raw is None:
        return None
    cleaned = raw.strip().replace(",", "")
    if cleaned.lower() in _MISSING_TOKENS:
        return None
    multiplier = 1.0
    if cleaned[-1:].lower() == "k":
        multiplier = 1_000.0
        cleaned = cleaned[:-1]
    elif cleaned[-1:].lower() == "m":
        multiplier = 1_000_000.0
        cleaned = cleaned[:-1]
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def is_missing_cell(raw: str | None) -> bool:
    return raw is None or raw.strip().lower() in _MISSING_TOKENS


def extract_numbers(text: str) -> list[float]:
    """Extract numeric values from agent output (handling commas and optional k/M/B suffixes)."""
    values: list[float] = []
    for match in _NUMBER_RE.finditer(text):
        num_str = match.group(1).replace(",", "")
        suffix = (match.group(2) or "").lower()
        try:
            val = float(num_str)
        except ValueError:
            continue
        values.append(val)
        if suffix == "k":
            values.append(val * 1_000.0)
        elif suffix == "m":
            values.append(val * 1_000_000.0)
        elif suffix == "b":
            values.append(val * 1_000_000_000.0)
    return values


def _has_number(
    numbers: list[float],
    target: float,
    *,
    abs_tol: float = 0.0,
    rel_tol: float = 0.0,
) -> bool:
    tol = max(abs_tol, abs(target) * rel_tol)
    return any(abs(num - target) <= tol for num in numbers)


def _contains_ci(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def _contains_404_acknowledgement(text: str) -> bool:
    lowered = text.lower()
    markers = ("404", "not found", "does not exist", "doesn't exist", "not exist", "nonexistent", "missing")
    return any(m in lowered for m in markers)


def _check_all(checks: list[tuple[str, bool]], expected: dict[str, Any]) -> EvaluationResult:
    total = len(checks)
    passed_count = sum(1 for _, ok in checks if ok)
    failed_names = [name for name, ok in checks if not ok]
    score = round(passed_count / total, 4) if total else 0.0
    if not failed_names:
        return EvaluationResult(passed=True, score=1.0, reason="all checks passed", expected=expected)
    return EvaluationResult(
        passed=False,
        score=score,
        reason=f"failed checks: {', '.join(failed_names)}",
        expected=expected,
    )


def evaluate_answer(
    eval_spec: dict[str, Any],
    answer: Any,
    *,
    cache: GroundTruthCache | None = None,
) -> EvaluationResult:
    """Evaluate an agent's final answer deterministically against live or CSV ground truth."""
    gt = cache or GroundTruthCache()
    text = "" if answer is None else str(answer)
    if not text.strip():
        return EvaluationResult(passed=False, score=0.0, reason="empty answer", expected={})

    numbers = extract_numbers(text)
    kind = eval_spec["kind"]

    if kind == "pypi_version_and_requires_python":
        data = gt.pypi(eval_spec["package"])
        version = str(data["info"].get("version") or "")
        req_py = str(data["info"].get("requires_python") or "")
        # Accept either full specifier (e.g. '>=3.7') or core version digits (e.g. '3.7')
        req_digits = re.search(r"\d+\.\d+", req_py)
        req_ok = _contains_ci(text, req_py) or (req_digits is not None and req_digits.group(0) in text)
        return _check_all(
            [("version", _contains_ci(text, version)), ("requires_python", req_ok)],
            {"version": version, "requires_python": req_py},
        )

    if kind == "pypi_version_and_release_count":
        data = gt.pypi(eval_spec["package"])
        version = str(data["info"].get("version") or "")
        rc = int(data["release_count"])
        return _check_all(
            [
                ("version", _contains_ci(text, version)),
                ("release_count", _has_number(numbers, rc, abs_tol=1)),
            ],
            {"version": version, "release_count": rc},
        )

    if kind == "npm_version_and_downloads":
        data = gt.npm(eval_spec["package"])
        version = str(data["metadata"].get("version") or "")
        downloads = int(data["monthly_downloads"] or 0)
        return _check_all(
            [
                ("version", _contains_ci(text, version)),
                ("monthly_downloads", _has_number(numbers, downloads, rel_tol=0.01, abs_tol=10)),
            ],
            {"version": version, "monthly_downloads": downloads},
        )

    if kind == "npm_version_and_license":
        data = gt.npm(eval_spec["package"])
        version = str(data["metadata"].get("version") or "")
        lic = str(data["metadata"].get("license") or "")
        return _check_all(
            [("version", _contains_ci(text, version)), ("license", _contains_ci(text, lic))],
            {"version": version, "license": lic},
        )

    if kind == "weather_daily_point":
        data = gt.weather(eval_spec["latitude"], eval_spec["longitude"], eval_spec["days"])
        val = float(data["daily"][eval_spec["field"]][eval_spec["day_index"]])
        return _check_all(
            [("temperature", _has_number(numbers, val, abs_tol=0.35))],
            {eval_spec["field"]: val},
        )

    if kind == "hn_item_author_and_title":
        item = gt.hn_item(eval_spec["item_id"])
        author = str(item.get("by") or "")
        title = str(item.get("title") or "")
        title_ok = _contains_ci(text, title) or _contains_ci(text, "dropbox")
        return _check_all(
            [("author", _contains_ci(text, author)), ("title", title_ok)],
            {"by": author, "title": title},
        )

    if kind == "csv_row_license_and_score":
        rows = gt.csv_rows()
        row = next(r for r in rows if r["package"] == eval_spec["package"])
        lic = row["license"]
        score_val = float(row["security_score"])
        return _check_all(
            [
                ("license", _contains_ci(text, lic)),
                ("security_score", _has_number(numbers, score_val, abs_tol=0.05)),
            ],
            {"license": lic, "security_score": score_val},
        )

    if kind == "pypi_max_releases":
        counts = {p: int(gt.pypi(p)["release_count"]) for p in eval_spec["packages"]}
        best_pkg = max(counts, key=lambda k: counts[k])
        best_count = counts[best_pkg]
        return _check_all(
            [
                ("max_package", _contains_ci(text, best_pkg)),
                ("max_release_count", _has_number(numbers, best_count, abs_tol=1)),
            ],
            {"best_pkg": best_pkg, "best_count": best_count, "counts": counts},
        )

    if kind == "pypi_sum_and_min_releases":
        counts = {p: int(gt.pypi(p)["release_count"]) for p in eval_spec["packages"]}
        total = sum(counts.values())
        min_pkg = min(counts, key=lambda k: counts[k])
        return _check_all(
            [
                ("total_releases", _has_number(numbers, total, abs_tol=2)),
                ("min_package", _contains_ci(text, min_pkg)),
            ],
            {"total_releases": total, "min_pkg": min_pkg, "counts": counts},
        )

    if kind == "npm_rank_highest_lowest":
        dls = {p: int(gt.npm(p)["monthly_downloads"] or 0) for p in eval_spec["packages"]}
        highest = max(dls, key=lambda k: dls[k])
        lowest = min(dls, key=lambda k: dls[k])
        return _check_all(
            [
                ("highest_package", _contains_ci(text, highest)),
                ("lowest_package", _contains_ci(text, lowest)),
            ],
            {"highest": highest, "lowest": lowest, "downloads": dls},
        )

    if kind == "npm_avg_and_max_downloads":
        dls = {p: int(gt.npm(p)["monthly_downloads"] or 0) for p in eval_spec["packages"]}
        avg_dl = sum(dls.values()) / len(dls)
        highest = max(dls, key=lambda k: dls[k])
        return _check_all(
            [
                ("avg_downloads", _has_number(numbers, avg_dl, rel_tol=0.015, abs_tol=100)),
                ("highest_package", _contains_ci(text, highest)),
            ],
            {"avg_downloads": round(avg_dl), "highest": highest, "downloads": dls},
        )

    if kind == "weather_avg_and_warmest":
        temps: dict[str, float] = {}
        for city in eval_spec["cities"]:
            w = gt.weather(city["lat"], city["lon"], eval_spec["days"])
            temps[city["name"]] = float(w["daily"]["temperature_2m_max"][eval_spec["day_index"]])
        avg_t = sum(temps.values()) / len(temps)
        warmest = max(temps, key=lambda k: temps[k])
        return _check_all(
            [
                ("avg_max_temp", _has_number(numbers, avg_t, abs_tol=0.35)),
                ("warmest_city", _contains_ci(text, warmest)),
            ],
            {"avg_max_temp": round(avg_t, 2), "warmest": warmest, "temps": temps},
        )

    if kind == "weather_max_daily_swing":
        swings: dict[str, float] = {}
        idx = eval_spec["day_index"]
        for city in eval_spec["cities"]:
            w = gt.weather(city["lat"], city["lon"], eval_spec["days"])
            hi = float(w["daily"]["temperature_2m_max"][idx])
            lo = float(w["daily"]["temperature_2m_min"][idx])
            swings[city["name"]] = round(hi - lo, 2)
        best_city = max(swings, key=lambda k: swings[k])
        best_swing = swings[best_city]
        return _check_all(
            [
                ("max_swing_city", _contains_ci(text, best_city)),
                ("max_swing_value", _has_number(numbers, best_swing, abs_tol=0.4)),
            ],
            {"best_city": best_city, "best_swing": best_swing, "swings": swings},
        )

    if kind == "hn_top_avg_score_and_missing_url":
        data = gt.hn_top(eval_spec["limit"])
        stories = data["stories"]
        scores = [int(s.get("score") or 0) for s in stories]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        missing_url = sum(1 for s in stories if not s.get("url"))
        return _check_all(
            [
                ("avg_score", _has_number(numbers, avg_score, abs_tol=15.0, rel_tol=0.05)),
                ("missing_url_count", _has_number(numbers, missing_url, abs_tol=1.0)),
            ],
            {"avg_score": round(avg_score, 2), "missing_url_count": missing_url},
        )

    if kind == "hn_top_highest_score":
        data = gt.hn_top(eval_spec["limit"])
        stories = data["stories"]
        top_story = max(stories, key=lambda s: int(s.get("score") or 0))
        top_id = int(top_story["id"])
        top_score = int(top_story.get("score") or 0)
        return _check_all(
            [
                ("top_story_id", _has_number(numbers, top_id, abs_tol=0)),
                ("top_story_score", _has_number(numbers, top_score, abs_tol=20.0, rel_tol=0.05)),
            ],
            {"top_id": top_id, "top_score": top_score},
        )

    if kind == "csv_category_avg_score_and_maintainers":
        rows = gt.csv_rows(eval_spec["category"])
        scores = [float(r["security_score"]) for r in rows if not is_missing_cell(r["security_score"])]
        maintainers = [int(r["maintainers_count"]) for r in rows if not is_missing_cell(r["maintainers_count"])]
        avg_score = sum(scores) / len(scores)
        total_maint = sum(maintainers)
        return _check_all(
            [
                ("avg_security_score", _has_number(numbers, avg_score, abs_tol=0.05)),
                ("total_maintainers", _has_number(numbers, total_maint, abs_tol=0)),
            ],
            {"avg_security_score": round(avg_score, 2), "total_maintainers": total_maint},
        )

    if kind == "pypi_max_and_spread":
        counts = {p: int(gt.pypi(p)["release_count"]) for p in eval_spec["packages"]}
        best_pkg = max(counts, key=lambda k: counts[k])
        spread = max(counts.values()) - min(counts.values())
        return _check_all(
            [
                ("max_package", _contains_ci(text, best_pkg)),
                ("release_spread", _has_number(numbers, spread, abs_tol=2)),
            ],
            {"best_pkg": best_pkg, "spread": spread, "counts": counts},
        )

    if kind == "csv_all_valid_stars_count_and_sum":
        rows = gt.csv_rows()
        stars = [parse_messy_number(r["stars_raw"]) for r in rows]
        valid = [int(round(v)) for v in stars if v is not None]
        return _check_all(
            [
                ("valid_count", _has_number(numbers, len(valid), abs_tol=0)),
                ("total_stars", _has_number(numbers, sum(valid), abs_tol=5)),
            ],
            {"valid_count": len(valid), "total_stars": sum(valid)},
        )

    if kind == "csv_ai_agents_messy_audit":
        rows = gt.csv_rows("ai_agents")
        missing_stars_pkg = next(r["package"] for r in rows if parse_messy_number(r["stars_raw"]) is None)
        missing_maint_pkg = next(r["package"] for r in rows if is_missing_cell(r["maintainers_count"]))
        valid_stars = [parse_messy_number(r["stars_raw"]) for r in rows if parse_messy_number(r["stars_raw"]) is not None]
        avg_stars = sum(valid_stars) / len(valid_stars)
        return _check_all(
            [
                ("missing_stars_pkg", _contains_ci(text, missing_stars_pkg)),
                ("missing_maint_pkg", _contains_ci(text, missing_maint_pkg)),
                ("avg_valid_stars", _has_number(numbers, avg_stars, abs_tol=10.0)),
            ],
            {
                "missing_stars_pkg": missing_stars_pkg,
                "missing_maint_pkg": missing_maint_pkg,
                "avg_valid_stars": round(avg_stars, 1),
            },
        )

    if kind == "csv_missing_fields_in_categories":
        cats = {c.lower() for c in eval_spec["categories"]}
        rows = [r for r in gt.csv_rows() if r["category"].lower() in cats]
        matched = [
            r["package"]
            for r in rows
            if is_missing_cell(r["open_issues_raw"])
            or is_missing_cell(r["last_release_date"])
            or is_missing_cell(r["security_score"])
        ]
        checks = [(f"pkg_{pkg}", _contains_ci(text, pkg)) for pkg in matched]
        checks.append(("count", _has_number(numbers, len(matched), abs_tol=0)))
        return _check_all(checks, {"packages": matched, "count": len(matched)})

    if kind == "csv_median_and_top2_security_score":
        rows = gt.csv_rows()
        scored = [
            (r["package"], float(r["security_score"]))
            for r in rows
            if not is_missing_cell(r["security_score"])
        ]
        median_val = statistics.median([s for _, s in scored])
        top2 = [p for p, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:2]]
        return _check_all(
            [
                ("median_score", _has_number(numbers, median_val, abs_tol=0.05)),
                ("top1_pkg", _contains_ci(text, top2[0])),
                ("top2_pkg", _contains_ci(text, top2[1])),
            ],
            {"median": median_val, "top2": top2},
        )

    if kind == "csv_release_date_stats":
        rows = gt.csv_rows()
        dated = [
            (r["package"], r["last_release_date"].strip())
            for r in rows
            if not is_missing_cell(r["last_release_date"])
        ]
        nov_dec = [p for p, d in dated if d.startswith("2026-11") or d.startswith("2026-12")]
        oldest_pkg, oldest_date = min(dated, key=lambda x: x[1])
        return _check_all(
            [
                ("nov_dec_count", _has_number(numbers, len(nov_dec), abs_tol=0)),
                ("oldest_pkg", _contains_ci(text, oldest_pkg)),
            ],
            {"nov_dec_count": len(nov_dec), "oldest_pkg": oldest_pkg, "oldest_date": oldest_date},
        )

    if kind == "pypi_404_and_valid":
        data = gt.pypi(eval_spec["valid_package"])
        version = str(data["info"].get("version") or "")
        return _check_all(
            [
                ("valid_version", _contains_ci(text, version)),
                ("missing_404_acknowledged", _contains_404_acknowledgement(text)),
            ],
            {"valid_version": version, "missing_package": eval_spec["missing_package"]},
        )

    if kind == "npm_404_and_valid":
        data = gt.npm(eval_spec["valid_package"])
        version = str(data["metadata"].get("version") or "")
        return _check_all(
            [
                ("valid_version", _contains_ci(text, version)),
                ("missing_404_acknowledged", _contains_404_acknowledgement(text)),
            ],
            {"valid_version": version, "missing_package": eval_spec["missing_package"]},
        )

    if kind == "weather_hourly_stats":
        data = gt.weather(eval_spec["latitude"], eval_spec["longitude"], eval_spec["days"])
        temps = [float(t) for t in data["hourly"]["temperature_2m"]]
        lo = min(temps)
        hi = max(temps)
        avg = sum(temps) / len(temps)
        return _check_all(
            [
                ("hourly_min", _has_number(numbers, lo, abs_tol=0.35)),
                ("hourly_max", _has_number(numbers, hi, abs_tol=0.35)),
                ("hourly_mean", _has_number(numbers, avg, abs_tol=0.35)),
            ],
            {"min": lo, "max": hi, "mean": round(avg, 2)},
        )

    if kind == "csv_max_stars_per_maintainer":
        rows = gt.csv_rows()
        ratios: list[tuple[str, float]] = []
        for r in rows:
            s = parse_messy_number(r["stars_raw"])
            m = parse_messy_number(r["maintainers_count"])
            if s is not None and m is not None and m > 0:
                ratios.append((r["package"], s / m))
        best_pkg, best_ratio = max(ratios, key=lambda x: x[1])
        return _check_all(
            [
                ("best_pkg", _contains_ci(text, best_pkg)),
                ("best_ratio", _has_number(numbers, best_ratio, abs_tol=2.0)),
            ],
            {"best_pkg": best_pkg, "best_ratio": round(best_ratio, 1)},
        )

    if kind == "hn_three_historical_items":
        items = [gt.hn_item(iid) for iid in eval_spec["item_ids"]]
        comment_item = next(it for it in items if it.get("type") == "comment")
        scored_items = [it for it in items if isinstance(it.get("score"), int)]
        best_item = max(scored_items, key=lambda it: int(it["score"]))
        return _check_all(
            [
                ("comment_id", _has_number(numbers, int(comment_item["id"]), abs_tol=0)),
                ("highest_score_id", _has_number(numbers, int(best_item["id"]), abs_tol=0)),
                ("highest_score", _has_number(numbers, int(best_item["score"]), abs_tol=5)),
            ],
            {
                "comment_id": int(comment_item["id"]),
                "highest_score_id": int(best_item["id"]),
                "highest_score": int(best_item["score"]),
            },
        )

    if kind == "pypi_compare_two_releases":
        rc_a = int(gt.pypi(eval_spec["pkg_a"])["release_count"])
        rc_b = int(gt.pypi(eval_spec["pkg_b"])["release_count"])
        winner = eval_spec["pkg_a"] if rc_a >= rc_b else eval_spec["pkg_b"]
        diff = abs(rc_a - rc_b)
        return _check_all(
            [
                ("winner", _contains_ci(text, winner)),
                ("diff", _has_number(numbers, diff, abs_tol=2)),
            ],
            {"winner": winner, "diff": diff, eval_spec["pkg_a"]: rc_a, eval_spec["pkg_b"]: rc_b},
        )

    if kind == "conv_d01_turn3":
        pkg_a, pkg_b = eval_spec["pkg_a"], eval_spec["pkg_b"]
        rc_a = int(gt.pypi(pkg_a)["release_count"])
        rc_b = int(gt.pypi(pkg_b)["release_count"])
        rel_winner = pkg_a if rc_a >= rc_b else pkg_b
        rows = {r["package"]: float(r["security_score"]) for r in gt.csv_rows() if r["package"] in (pkg_a, pkg_b)}
        sec_winner = max(rows, key=lambda k: rows[k])
        return _check_all(
            [
                ("sec_winner", _contains_ci(text, sec_winner)),
                ("score_a", _has_number(numbers, rows[pkg_a], abs_tol=0.05)),
                ("score_b", _has_number(numbers, rows[pkg_b], abs_tol=0.05)),
                ("release_winner", _contains_ci(text, rel_winner)),
            ],
            {"sec_winner": sec_winner, "scores": rows, "release_winner": rel_winner},
        )

    if kind == "npm_compare_two_downloads":
        pkg_a, pkg_b = eval_spec["pkg_a"], eval_spec["pkg_b"]
        dl_a = int(gt.npm(pkg_a)["monthly_downloads"] or 0)
        dl_b = int(gt.npm(pkg_b)["monthly_downloads"] or 0)
        winner = pkg_a if dl_a >= dl_b else pkg_b
        ratio = max(dl_a, dl_b) / max(1, min(dl_a, dl_b))
        return _check_all(
            [
                ("winner", _contains_ci(text, winner)),
                ("ratio", _has_number(numbers, ratio, abs_tol=0.08, rel_tol=0.02)),
            ],
            {"winner": winner, "ratio": round(ratio, 2), pkg_a: dl_a, pkg_b: dl_b},
        )

    if kind == "npm_recall_two_versions_and_winner":
        pkg_a, pkg_b = eval_spec["pkg_a"], eval_spec["pkg_b"]
        da, db = gt.npm(pkg_a), gt.npm(pkg_b)
        va, vb = str(da["metadata"].get("version") or ""), str(db["metadata"].get("version") or "")
        winner = pkg_a if int(da["monthly_downloads"] or 0) >= int(db["monthly_downloads"] or 0) else pkg_b
        return _check_all(
            [
                ("version_a", _contains_ci(text, va)),
                ("version_b", _contains_ci(text, vb)),
                ("winner", _contains_ci(text, winner)),
            ],
            {pkg_a: va, pkg_b: vb, "winner": winner},
        )

    if kind in ("weather_compare_two_cities", "weather_recall_two_cities"):
        ca, cb = eval_spec["city_a"], eval_spec["city_b"]
        idx = eval_spec["day_index"]
        ta = float(gt.weather(ca["lat"], ca["lon"], eval_spec["days"])["daily"]["temperature_2m_max"][idx])
        tb = float(gt.weather(cb["lat"], cb["lon"], eval_spec["days"])["daily"]["temperature_2m_max"][idx])
        diff = tb - ta
        warmer = cb["name"] if tb >= ta else ca["name"]
        if kind == "weather_compare_two_cities":
            checks = [
                ("city_b_temp", _has_number(numbers, tb, abs_tol=0.35)),
                ("temp_diff", _has_number(numbers, diff, abs_tol=0.45) or _has_number(numbers, abs(diff), abs_tol=0.45)),
            ]
        else:
            checks = [
                ("city_a_temp", _has_number(numbers, ta, abs_tol=0.35)),
                ("city_b_temp", _has_number(numbers, tb, abs_tol=0.35)),
                ("warmer_city", _contains_ci(text, warmer)),
                ("abs_diff", _has_number(numbers, abs(diff), abs_tol=0.45)),
            ]
        return _check_all(checks, {ca["name"]: ta, cb["name"]: tb, "warmer": warmer, "diff": round(diff, 2)})

    if kind in ("csv_http_client_turn1", "csv_http_client_turn2", "csv_http_client_turn3"):
        rows = gt.csv_rows("http_client")
        na_pkg = next(r["package"] for r in rows if is_missing_cell(r["security_score"]))
        valid_scores = [float(r["security_score"]) for r in rows if not is_missing_cell(r["security_score"])]
        avg_score = sum(valid_scores) / len(valid_scores)
        star_pairs = [
            (r["package"], int(round(parse_messy_number(r["stars_raw"]) or 0)))
            for r in rows
            if parse_messy_number(r["stars_raw"]) is not None
        ]
        top_pkg, top_stars = max(star_pairs, key=lambda x: x[1])
        expected = {
            "na_pkg": na_pkg,
            "avg_score": round(avg_score, 2),
            "top_pkg": top_pkg,
            "top_stars": top_stars,
        }
        if kind == "csv_http_client_turn1":
            return _check_all(
                [
                    ("na_pkg", _contains_ci(text, na_pkg)),
                    ("avg_score", _has_number(numbers, avg_score, abs_tol=0.05)),
                ],
                expected,
            )
        if kind == "csv_http_client_turn2":
            return _check_all(
                [
                    ("top_pkg", _contains_ci(text, top_pkg)),
                    ("top_stars", _has_number(numbers, top_stars, abs_tol=0)),
                ],
                expected,
            )
        return _check_all(
            [
                ("na_pkg", _contains_ci(text, na_pkg)),
                ("avg_score", _has_number(numbers, avg_score, abs_tol=0.05)),
                ("top_pkg", _contains_ci(text, top_pkg)),
                ("top_stars", _has_number(numbers, top_stars, abs_tol=0)),
            ],
            expected,
        )

    raise ValueError(f"Unknown eval_spec kind: {kind!r}")
