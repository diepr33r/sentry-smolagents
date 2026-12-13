"""Five 100%-free real-API & local-data tools for the smolagents benchmark (V1 baseline & V2 projected)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Optional

import httpx
from smolagents import Tool, tool

HTTP_TIMEOUT_SECONDS = 15.0
PYPI_DESCRIPTION_MAX_CHARS = 1200
HTTP_HEADERS = {
    "User-Agent": "sentry-smolagents-benchmark/0.2 (+https://sentry.io)",
    "Accept": "application/json",
}

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_CSV_PATH = PROJECT_ROOT / "data" / "oss_packages_audit.csv"


def _http_get_json(url: str, *, params: dict[str, Any] | None = None) -> Any:
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, headers=HTTP_HEADERS, follow_redirects=True) as client:
        response = client.get(url, params=params)
        if response.status_code == 404:
            raise ValueError(f"Resource not found (HTTP 404): {url}")
        response.raise_for_status()
        return response.json()


def fetch_pypi_raw(package_name: str, *, max_description_chars: int | None = None) -> dict[str, Any]:
    """Fetch real PyPI JSON payload for a package."""
    clean_name = package_name.strip()
    if not clean_name:
        raise ValueError("package_name must not be empty")
    url = f"https://pypi.org/pypi/{clean_name}/json"
    data = _http_get_json(url)
    info = dict(data.get("info") or {})
    if max_description_chars is not None:
        desc = info.get("description")
        if isinstance(desc, str) and len(desc) > max_description_chars:
            info["description"] = desc[:max_description_chars] + "... [truncated]"
    releases = data.get("releases") or {}
    return {
        "info": info,
        "releases": list(releases.keys()),
        "release_count": len(releases),
    }


def fetch_npm_raw(package_name: str) -> dict[str, Any]:
    """Fetch real npm registry metadata (/latest) combined with last-month download count."""
    clean_name = package_name.strip()
    if not clean_name:
        raise ValueError("package_name must not be empty")
    meta_url = f"https://registry.npmjs.org/{clean_name}/latest"
    dl_url = f"https://api.npmjs.org/downloads/point/last-month/{clean_name}"

    metadata = _http_get_json(meta_url)
    downloads_data: dict[str, Any] = {}
    try:
        downloads_data = _http_get_json(dl_url)
    except ValueError:
        downloads_data = {"downloads": None, "start": None, "end": None}

    return {
        "metadata": metadata,
        "monthly_downloads": downloads_data.get("downloads"),
        "downloads_start": downloads_data.get("start"),
        "downloads_end": downloads_data.get("end"),
    }


def fetch_weather_raw(latitude: float, longitude: float, days: int = 3) -> dict[str, Any]:
    """Fetch real hourly + daily weather forecast JSON from Open-Meteo."""
    clamped_days = max(1, min(int(days), 7))
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "hourly": "temperature_2m,precipitation_probability",
        "daily": "temperature_2m_max,temperature_2m_min",
        "forecast_days": clamped_days,
        "timezone": "UTC",
    }
    return _http_get_json(url, params=params)


def fetch_hn_item_raw(item_id: int) -> dict[str, Any]:
    """Fetch a single real Hacker News item by ID."""
    url = f"https://hacker-news.firebaseio.com/v0/item/{int(item_id)}.json"
    data = _http_get_json(url)
    if data is None:
        raise ValueError(f"Hacker News item {item_id} not found (null payload)")
    return data


def fetch_hn_top_stories_raw(limit: int = 5) -> dict[str, Any]:
    """Fetch top Hacker News story IDs and full item payloads."""
    clamped_limit = max(1, min(int(limit), 25))
    ids = _http_get_json("https://hacker-news.firebaseio.com/v0/topstories.json")
    selected_ids = [int(i) for i in (ids or [])[:clamped_limit]]
    stories: list[dict[str, Any]] = []
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, headers=HTTP_HEADERS, follow_redirects=True) as client:
        for sid in selected_ids:
            resp = client.get(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json")
            resp.raise_for_status()
            item = resp.json()
            if isinstance(item, dict):
                stories.append(item)
    return {
        "story_ids": selected_ids,
        "stories": stories,
    }


def load_oss_audit_rows(
    filter_category: Optional[str] = None,
    *,
    csv_path: Path = DATA_CSV_PATH,
) -> list[dict[str, str]]:
    """Load rows from data/oss_packages_audit.csv, optionally filtering by category."""
    cat = (filter_category or "").strip().lower()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if cat:
        rows = [row for row in rows if (row.get("category") or "").strip().lower() == cat]
    return rows


def read_oss_audit_csv_text(filter_category: Optional[str] = None, *, csv_path: Path = DATA_CSV_PATH) -> str:
    """Return raw CSV text from data/oss_packages_audit.csv (filtered by category if specified)."""
    cat = (filter_category or "").strip().lower()
    if not cat:
        return csv_path.read_text(encoding="utf-8")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        filtered = [row for row in reader if (row.get("category") or "").strip().lower() == cat]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(filtered)
    return buf.getvalue()


@tool
def get_pypi_package_info(package_name: str) -> str:
    """Fetch full PyPI package metadata ('info', with README description capped at 1200 chars) and release version list ('releases', 'release_count') from PyPI JSON API.

    Raises an error if the package does not exist (HTTP 404).

    Args:
        package_name: Exact PyPI package name (e.g., 'sentry-sdk', 'fastapi').
    """
    payload = fetch_pypi_raw(package_name, max_description_chars=PYPI_DESCRIPTION_MAX_CHARS)
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_npm_package_info(package_name: str) -> str:
    """Fetch npm package '/latest' metadata and last-month download count ('monthly_downloads') from npm registry APIs.

    Raises an error if the package does not exist (HTTP 404).

    Args:
        package_name: Exact npm package name (e.g., 'axios', 'zod').
    """
    payload = fetch_npm_raw(package_name)
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_weather_forecast(latitude: float, longitude: float, days: int = 3) -> str:
    """Fetch hourly (temperature_2m, precipitation_probability) and daily (temperature_2m_max, temperature_2m_min) forecast JSON from Open-Meteo.

    Args:
        latitude: Geographic latitude in decimal degrees (e.g., 35.6762 for Tokyo).
        longitude: Geographic longitude in decimal degrees (e.g., 139.6503 for Tokyo).
        days: Number of forecast days between 1 and 7 (default 3).
    """
    payload = fetch_weather_raw(latitude=latitude, longitude=longitude, days=days)
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_hn_stories(limit: int = 5) -> str:
    """Fetch top Hacker News stories from the live Hacker News Firebase API.

    Returns JSON with keys 'story_ids' and 'stories' (each story is raw HN item JSON; some items naturally omit 'url' or 'descendants').

    Args:
        limit: Number of top stories to fetch between 1 and 25 (default 5).
    """
    payload = fetch_hn_top_stories_raw(limit=limit)
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_hn_item(item_id: int) -> str:
    """Fetch a single Hacker News item's raw JSON by numeric item ID from the Hacker News Firebase API.

    Args:
        item_id: Numeric Hacker News item ID (e.g., 8863).
    """
    payload = fetch_hn_item_raw(item_id)
    return json.dumps(payload, ensure_ascii=False)


@tool
def read_oss_audit_csv(filter_category: Optional[str] = None) -> str:
    """Read the local OSS packages audit CSV dataset containing package metrics (may include messy values like 'N/A', empty cells, commas, or 'k' suffixes).

    Args:
        filter_category: Optional category filter ('observability', 'ai_agents', 'web_framework', 'http_client', 'testing'). Pass None or empty string for all rows.
    """
    return read_oss_audit_csv_text(filter_category)


def _compact_str(value: Any, max_chars: int = 160) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split()).strip()
    if not text:
        return None
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _extract_compact_license(info: dict[str, Any]) -> str | None:
    expr = info.get("license_expression")
    if isinstance(expr, str) and expr.strip():
        return _compact_str(expr, 80)
    raw_lic = info.get("license")
    if isinstance(raw_lic, str) and raw_lic.strip():
        first_line = next((ln.strip() for ln in raw_lic.splitlines() if ln.strip()), "")
        if first_line:
            return _compact_str(first_line, 80)
    classifiers = info.get("classifiers") or []
    for cls in classifiers:
        if isinstance(cls, str) and cls.startswith("License :: OSI Approved ::"):
            parts = [p.strip() for p in cls.split("::")]
            if parts:
                return _compact_str(parts[-1], 80)
    return None


def _extract_latest_release_date(raw_pypi_json: dict[str, Any], version: str | None) -> str | None:
    urls = raw_pypi_json.get("urls") or []
    candidates = list(urls)
    if not candidates and version:
        releases = raw_pypi_json.get("releases") or {}
        if isinstance(releases, dict):
            candidates = list(releases.get(version) or [])
    dates: list[str] = []
    for entry in candidates:
        if not isinstance(entry, dict):
            continue
        ts = entry.get("upload_time_iso_8601") or entry.get("upload_time")
        if isinstance(ts, str) and len(ts) >= 10:
            dates.append(ts[:10])
    return max(dates) if dates else None


def project_pypi_v2(raw_pypi_json: dict[str, Any], package_name: str = "") -> dict[str, Any]:
    """Project raw PyPI JSON into a compact <500B V2 schema (Fix #1)."""
    info = raw_pypi_json.get("info") or {}
    releases = raw_pypi_json.get("releases") or {}
    version = info.get("version")
    release_count = (
        int(raw_pypi_json["release_count"])
        if "release_count" in raw_pypi_json and isinstance(raw_pypi_json["release_count"], int)
        else len(releases)
    )
    return {
        "name": info.get("name") or package_name.strip(),
        "version": version,
        "requires_python": info.get("requires_python"),
        "license": _extract_compact_license(info),
        "release_count": release_count,
        "latest_release_date": _extract_latest_release_date(raw_pypi_json, version),
        "summary": _compact_str(info.get("summary"), 160),
    }


def fetch_pypi_v2(package_name: str) -> dict[str, Any]:
    """Fetch real PyPI JSON and apply V2 output projection."""
    clean_name = package_name.strip()
    if not clean_name:
        raise ValueError("package_name must not be empty")
    raw = _http_get_json(f"https://pypi.org/pypi/{clean_name}/json")
    return project_pypi_v2(raw, package_name=clean_name)


def project_npm_v2(raw_npm: dict[str, Any], package_name: str = "") -> dict[str, Any]:
    """Project raw npm metadata + downloads into compact V2 schema (Fix #1)."""
    meta = raw_npm.get("metadata") or {}
    lic = meta.get("license")
    if isinstance(lic, dict):
        lic = lic.get("type") or lic.get("name")
    deps = meta.get("dependencies")
    deps_count = len(deps) if isinstance(deps, dict) else 0
    return {
        "name": meta.get("name") or package_name.strip(),
        "version": meta.get("version"),
        "license": _compact_str(lic, 80),
        "monthly_downloads": raw_npm.get("monthly_downloads"),
        "dependencies_count": deps_count,
        "description": _compact_str(meta.get("description"), 160),
    }


def fetch_npm_v2(package_name: str) -> dict[str, Any]:
    """Fetch real npm registry info + monthly downloads and apply V2 projection."""
    raw = fetch_npm_raw(package_name)
    return project_npm_v2(raw, package_name=package_name)


def project_weather_v2(raw_weather: dict[str, Any]) -> dict[str, Any]:
    """Project Open-Meteo raw forecast into compact daily + hourly_summary schema (Fix #1)."""
    hourly = raw_weather.get("hourly") or {}
    times = hourly.get("time") or []
    temps_raw = hourly.get("temperature_2m") or []
    precips_raw = hourly.get("precipitation_probability") or []

    temp_pairs = [
        (float(t), times[idx] if idx < len(times) else None)
        for idx, t in enumerate(temps_raw)
        if t is not None
    ]
    precips = [int(p) for p in precips_raw if p is not None]

    if temp_pairs:
        max_pair = max(temp_pairs, key=lambda pair: pair[0])
        min_pair = min(temp_pairs, key=lambda pair: pair[0])
        avg_temp = round(sum(p[0] for p in temp_pairs) / len(temp_pairs), 2)
        hourly_summary = {
            "max_temp": round(max_pair[0], 2),
            "min_temp": round(min_pair[0], 2),
            "avg_temp": avg_temp,
            "max_precip_prob": max(precips) if precips else None,
            "hours_count": len(temp_pairs),
            "peak_temp_time": max_pair[1],
        }
    else:
        hourly_summary = {
            "max_temp": None,
            "min_temp": None,
            "avg_temp": None,
            "max_precip_prob": max(precips) if precips else None,
            "hours_count": 0,
            "peak_temp_time": None,
        }

    return {
        "latitude": raw_weather.get("latitude"),
        "longitude": raw_weather.get("longitude"),
        "timezone": raw_weather.get("timezone"),
        "daily": raw_weather.get("daily") or {},
        "hourly_summary": hourly_summary,
    }


def fetch_weather_v2(latitude: float, longitude: float, days: int = 3) -> dict[str, Any]:
    """Fetch real Open-Meteo forecast and apply V2 projection."""
    raw = fetch_weather_raw(latitude=latitude, longitude=longitude, days=days)
    return project_weather_v2(raw)


def project_hn_item_v2(item: dict[str, Any]) -> dict[str, Any]:
    """Project a Hacker News item into a clean, normalized compact V2 dict (Fix #1)."""
    raw_url = item.get("url")
    has_url = bool(isinstance(raw_url, str) and raw_url.strip())
    raw_score = item.get("score")
    score = int(raw_score) if isinstance(raw_score, (int, float)) else None
    raw_desc = item.get("descendants")
    descendants = int(raw_desc) if isinstance(raw_desc, (int, float)) else None
    return {
        "id": item.get("id"),
        "type": item.get("type"),
        "title": item.get("title"),
        "by": item.get("by"),
        "score": score,
        "descendants": descendants,
        "has_url": has_url,
        "url": raw_url.strip() if has_url else None,
    }


def fetch_hn_stories_v2(limit: int = 5) -> dict[str, Any]:
    """Fetch top Hacker News stories and project each item into compact V2 schema."""
    raw = fetch_hn_top_stories_raw(limit=limit)
    return {
        "story_ids": raw.get("story_ids") or [],
        "stories": [project_hn_item_v2(s) for s in (raw.get("stories") or [])],
    }


def fetch_hn_item_v2(item_id: int) -> dict[str, Any]:
    """Fetch a single Hacker News item and apply V2 projection."""
    raw = fetch_hn_item_raw(item_id)
    return project_hn_item_v2(raw)


def read_oss_audit_csv_v2_text(filter_category: Optional[str] = None, *, csv_path: Path = DATA_CSV_PATH) -> str:
    """Case-insensitive category filter on the real messy OSS CSV (preserves dirty cells for fair testing)."""
    cleaned = (filter_category or "").strip().lower()
    if cleaned in ("", "all", "*"):
        return read_oss_audit_csv_text(None, csv_path=csv_path)
    normalized = cleaned.replace(" ", "_").replace("-", "_")
    return read_oss_audit_csv_text(normalized, csv_path=csv_path)


def _build_v2_tools() -> list[Tool]:
    """Create V2 projected tools keeping identical tool names so benchmark prompts work 1-to-1."""

    @tool
    def get_pypi_package_info(package_name: str) -> str:
        """Fetch compact PyPI package metadata: {name, version, requires_python, license, release_count, latest_release_date, summary}.

        Raises an error if the package does not exist (HTTP 404).

        Args:
            package_name: Exact PyPI package name (e.g., 'sentry-sdk', 'fastapi').
        """
        return json.dumps(fetch_pypi_v2(package_name), ensure_ascii=False)

    @tool
    def get_npm_package_info(package_name: str) -> str:
        """Fetch compact npm package metadata: {name, version, license, monthly_downloads, dependencies_count, description}.

        Raises an error if the package does not exist (HTTP 404).

        Args:
            package_name: Exact npm package name (e.g., 'axios', 'zod').
        """
        return json.dumps(fetch_npm_v2(package_name), ensure_ascii=False)

    @tool
    def get_weather_forecast(latitude: float, longitude: float, days: int = 3) -> str:
        """Fetch compact Open-Meteo forecast with daily arrays (daily.temperature_2m_max, daily.temperature_2m_min) and hourly_summary (max_temp, min_temp, avg_temp, max_precip_prob, hours_count, peak_temp_time).

        Args:
            latitude: Geographic latitude in decimal degrees (e.g., 35.6762 for Tokyo).
            longitude: Geographic longitude in decimal degrees (e.g., 139.6503 for Tokyo).
            days: Number of forecast days between 1 and 7 (default 3).
        """
        return json.dumps(fetch_weather_v2(latitude=latitude, longitude=longitude, days=days), ensure_ascii=False)

    @tool
    def get_hn_stories(limit: int = 5) -> str:
        """Fetch compact top Hacker News stories: {story_ids, stories: [{id, type, title, by, score, descendants, has_url, url}]}.

        Args:
            limit: Number of top stories to fetch between 1 and 25 (default 5).
        """
        return json.dumps(fetch_hn_stories_v2(limit=limit), ensure_ascii=False)

    @tool
    def get_hn_item(item_id: int) -> str:
        """Fetch a single compact Hacker News item: {id, type, title, by, score, descendants, has_url, url}.

        Args:
            item_id: Numeric Hacker News item ID (e.g., 8863).
        """
        return json.dumps(fetch_hn_item_v2(item_id), ensure_ascii=False)

    @tool
    def read_oss_audit_csv(filter_category: Optional[str] = None) -> str:
        """Read the local OSS packages audit CSV dataset (preserves messy values like 'N/A', empty cells, commas, or 'k' suffixes; supports case-insensitive category filtering).

        Args:
            filter_category: Optional category filter ('observability', 'ai_agents', 'web_framework', 'http_client', 'testing'). Pass None or empty string for all rows.
        """
        return read_oss_audit_csv_v2_text(filter_category)

    return [
        get_pypi_package_info,
        get_npm_package_info,
        get_weather_forecast,
        get_hn_stories,
        get_hn_item,
        read_oss_audit_csv,
    ]


def build_benchmark_tools(mode: str = "v1") -> list[Tool]:
    """Return the benchmark tool set for 'v1' (raw baseline) or 'v2' (output-projected)."""
    normalized = (mode or "v1").strip().lower()
    if normalized == "v1":
        return [
            get_pypi_package_info,
            get_npm_package_info,
            get_weather_forecast,
            get_hn_stories,
            get_hn_item,
            read_oss_audit_csv,
        ]
    if normalized == "v2":
        return _build_v2_tools()
    raise ValueError(f"Unsupported benchmark tool mode: {mode!r}. Expected 'v1' or 'v2'.")
