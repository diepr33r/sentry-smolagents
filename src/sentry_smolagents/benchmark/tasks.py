"""Reproducible 40-turn benchmark suite (28 single-turn tasks + 4x3 multi-turn conversations)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkTask:
    """Single-turn benchmark task definition."""

    task_id: str
    category: str  # simple_lookup | multi_item_aggregation | messy_data_and_edge_cases
    prompt: str
    eval_spec: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConversationTurn:
    """One turn inside a multi-turn conversation benchmark."""

    turn_index: int  # 1, 2, 3
    prompt: str
    eval_spec: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkConversation:
    """Multi-turn conversation (3 turns sharing gen_ai.conversation.id with reset=False)."""

    conversation_key: str
    category: str  # multi_turn_conversation
    turns: tuple[ConversationTurn, ...]


SINGLE_TURN_TASKS: tuple[BenchmarkTask, ...] = (
    # =========================================================================
    # Category A: simple_lookup (8 tasks)
    # =========================================================================
    BenchmarkTask(
        task_id="A01",
        category="simple_lookup",
        prompt=(
            "Use get_pypi_package_info to look up 'sentry-sdk' on PyPI. "
            "Report its exact latest version and its requires_python specifier."
        ),
        eval_spec={"kind": "pypi_version_and_requires_python", "package": "sentry-sdk"},
    ),
    BenchmarkTask(
        task_id="A02",
        category="simple_lookup",
        prompt=(
            "Use get_pypi_package_info to look up 'httpx' on PyPI. "
            "Report its exact latest version and total release_count."
        ),
        eval_spec={"kind": "pypi_version_and_release_count", "package": "httpx"},
    ),
    BenchmarkTask(
        task_id="A03",
        category="simple_lookup",
        prompt=(
            "Use get_npm_package_info to look up 'zod' on npm. "
            "Report its latest version and its monthly_downloads count."
        ),
        eval_spec={"kind": "npm_version_and_downloads", "package": "zod"},
    ),
    BenchmarkTask(
        task_id="A04",
        category="simple_lookup",
        prompt=(
            "Use get_npm_package_info to look up 'axios' on npm. "
            "Report its latest version and its license."
        ),
        eval_spec={"kind": "npm_version_and_license", "package": "axios"},
    ),
    BenchmarkTask(
        task_id="A05",
        category="simple_lookup",
        prompt=(
            "Use get_weather_forecast for Tokyo (latitude=35.6762, longitude=139.6503, days=3). "
            "Report tomorrow's maximum temperature (daily.temperature_2m_max[1]) in Celsius."
        ),
        eval_spec={
            "kind": "weather_daily_point",
            "latitude": 35.6762,
            "longitude": 139.6503,
            "days": 3,
            "field": "temperature_2m_max",
            "day_index": 1,
        },
    ),
    BenchmarkTask(
        task_id="A06",
        category="simple_lookup",
        prompt=(
            "Use get_weather_forecast for London (latitude=51.5072, longitude=-0.1276, days=2). "
            "Report today's minimum temperature (daily.temperature_2m_min[0]) in Celsius."
        ),
        eval_spec={
            "kind": "weather_daily_point",
            "latitude": 51.5072,
            "longitude": -0.1276,
            "days": 2,
            "field": "temperature_2m_min",
            "day_index": 0,
        },
    ),
    BenchmarkTask(
        task_id="A07",
        category="simple_lookup",
        prompt=(
            "Use get_hn_item to fetch Hacker News item 8863. "
            "Report the author ('by') and the story title."
        ),
        eval_spec={"kind": "hn_item_author_and_title", "item_id": 8863},
    ),
    BenchmarkTask(
        task_id="A08",
        category="simple_lookup",
        prompt=(
            "Use read_oss_audit_csv with filter_category='observability' to inspect the 'sentry-sdk' row. "
            "Report its license and security_score."
        ),
        eval_spec={"kind": "csv_row_license_and_score", "package": "sentry-sdk"},
    ),
    # =========================================================================
    # Category B: multi_item_aggregation (10 tasks)
    # =========================================================================
    BenchmarkTask(
        task_id="B01",
        category="multi_item_aggregation",
        prompt=(
            "Compare these 5 PyPI packages using get_pypi_package_info: "
            "'sentry-sdk', 'httpx', 'pytest', 'pydantic', and 'rich'. "
            "Identify which package has the highest release_count and state its exact release_count."
        ),
        eval_spec={
            "kind": "pypi_max_releases",
            "packages": ["sentry-sdk", "httpx", "pytest", "pydantic", "rich"],
        },
    ),
    BenchmarkTask(
        task_id="B02",
        category="multi_item_aggregation",
        prompt=(
            "Fetch PyPI metadata for 'smolagents', 'fastapi', 'uvicorn', and 'click'. "
            "Calculate the total sum of release_count across all 4 packages and name the package with the fewest releases."
        ),
        eval_spec={
            "kind": "pypi_sum_and_min_releases",
            "packages": ["smolagents", "fastapi", "uvicorn", "click"],
        },
    ),
    BenchmarkTask(
        task_id="B03",
        category="multi_item_aggregation",
        prompt=(
            "Look up these 5 npm packages using get_npm_package_info: "
            "'zod', 'axios', 'lodash', 'express', and 'chalk'. "
            "Rank them by monthly_downloads descending and clearly state the #1 highest and #5 lowest package names."
        ),
        eval_spec={
            "kind": "npm_rank_highest_lowest",
            "packages": ["zod", "axios", "lodash", "express", "chalk"],
        },
    ),
    BenchmarkTask(
        task_id="B04",
        category="multi_item_aggregation",
        prompt=(
            "Look up 'vitest', 'jest', 'eslint', and 'prettier' using get_npm_package_info. "
            "Compute the average monthly_downloads across all 4 packages (rounded to the nearest integer) "
            "and state which package has the highest monthly_downloads."
        ),
        eval_spec={
            "kind": "npm_avg_and_max_downloads",
            "packages": ["vitest", "jest", "eslint", "prettier"],
        },
    ),
    BenchmarkTask(
        task_id="B05",
        category="multi_item_aggregation",
        prompt=(
            "Fetch 2-day weather forecasts (days=2) using get_weather_forecast for 4 cities: "
            "Tokyo (35.6762, 139.6503), London (51.5072, -0.1276), New York (40.7128, -74.0060), "
            "and Sydney (-33.8688, 151.2093). "
            "Compute the average of tomorrow's max temperature (daily.temperature_2m_max[1]) across all 4 cities "
            "(to 1 decimal place) and identify the warmest city tomorrow."
        ),
        eval_spec={
            "kind": "weather_avg_and_warmest",
            "days": 2,
            "day_index": 1,
            "cities": [
                {"name": "Tokyo", "lat": 35.6762, "lon": 139.6503},
                {"name": "London", "lat": 51.5072, "lon": -0.1276},
                {"name": "New York", "lat": 40.7128, "lon": -74.0060},
                {"name": "Sydney", "lat": -33.8688, "lon": 151.2093},
            ],
        },
    ),
    BenchmarkTask(
        task_id="B06",
        category="multi_item_aggregation",
        prompt=(
            "Fetch 2-day weather forecasts (days=2) using get_weather_forecast for 4 cities: "
            "Paris (48.8566, 2.3522), Berlin (52.5200, 13.4050), Cairo (30.0444, 31.2357), "
            "and Reykjavik (64.1466, -21.9426). "
            "Find which city has the largest Day-1 temperature swing (daily.temperature_2m_max[0] - daily.temperature_2m_min[0]) "
            "and report that swing in Celsius (to 1 decimal place)."
        ),
        eval_spec={
            "kind": "weather_max_daily_swing",
            "days": 2,
            "day_index": 0,
            "cities": [
                {"name": "Paris", "lat": 48.8566, "lon": 2.3522},
                {"name": "Berlin", "lat": 52.5200, "lon": 13.4050},
                {"name": "Cairo", "lat": 30.0444, "lon": 31.2357},
                {"name": "Reykjavik", "lat": 64.1466, "lon": -21.9426},
            ],
        },
    ),
    BenchmarkTask(
        task_id="B07",
        category="multi_item_aggregation",
        prompt=(
            "Fetch the top 5 Hacker News stories using get_hn_stories(limit=5). "
            "Compute the average 'score' of those 5 stories (treat missing score as 0) "
            "and report how many of those 5 stories are missing a 'url' field (or have an empty url)."
        ),
        eval_spec={"kind": "hn_top_avg_score_and_missing_url", "limit": 5},
    ),
    BenchmarkTask(
        task_id="B08",
        category="multi_item_aggregation",
        prompt=(
            "Fetch the top 6 Hacker News stories using get_hn_stories(limit=6). "
            "Identify the story with the highest 'score' among those 6 and report its numeric 'id' and 'score'."
        ),
        eval_spec={"kind": "hn_top_highest_score", "limit": 6},
    ),
    BenchmarkTask(
        task_id="B09",
        category="multi_item_aggregation",
        prompt=(
            "Read the 'observability' rows using read_oss_audit_csv(filter_category='observability'). "
            "Compute the average security_score (to 2 decimal places) and the total sum of maintainers_count "
            "across all observability packages."
        ),
        eval_spec={"kind": "csv_category_avg_score_and_maintainers", "category": "observability"},
    ),
    BenchmarkTask(
        task_id="B10",
        category="multi_item_aggregation",
        prompt=(
            "Compare PyPI release_count for 'fastapi', 'flask', and 'django' using get_pypi_package_info. "
            "State which package has the most releases and compute the difference (max release_count minus min release_count)."
        ),
        eval_spec={
            "kind": "pypi_max_and_spread",
            "packages": ["fastapi", "flask", "django"],
        },
    ),
    # =========================================================================
    # Category C: messy_data_and_edge_cases (10 tasks)
    # =========================================================================
    BenchmarkTask(
        task_id="C01",
        category="messy_data_and_edge_cases",
        prompt=(
            "Read the full CSV using read_oss_audit_csv(). "
            "Parse 'stars_raw' across all rows (handle plain integers, commas like '1,820', and 'k' suffixes like '21.4k' = 21400; "
            "ignore 'N/A' or empty values). Report the number of rows with valid stars and the exact total sum of stars."
        ),
        eval_spec={"kind": "csv_all_valid_stars_count_and_sum"},
    ),
    BenchmarkTask(
        task_id="C02",
        category="messy_data_and_edge_cases",
        prompt=(
            "Read the 'ai_agents' category using read_oss_audit_csv(filter_category='ai_agents'). "
            "Identify (1) which package has missing/'N/A' stars_raw, (2) which package has missing maintainers_count, "
            "and (3) the average parsed stars of the remaining valid ai_agents packages (to 1 decimal place)."
        ),
        eval_spec={"kind": "csv_ai_agents_messy_audit"},
    ),
    BenchmarkTask(
        task_id="C03",
        category="messy_data_and_edge_cases",
        prompt=(
            "Read all rows using read_oss_audit_csv(). "
            "Across the 'web_framework' and 'testing' categories ONLY, find every package that has a missing or 'N/A' value "
            "in any of: open_issues_raw, last_release_date, or security_score. "
            "List all matching package names and their total count."
        ),
        eval_spec={"kind": "csv_missing_fields_in_categories", "categories": ["web_framework", "testing"]},
    ),
    BenchmarkTask(
        task_id="C04",
        category="messy_data_and_edge_cases",
        prompt=(
            "Read all rows using read_oss_audit_csv(). "
            "Ignoring 'N/A' and empty cells in security_score, compute the median security_score across all valid rows "
            "and list the top 2 packages with the highest security_score."
        ),
        eval_spec={"kind": "csv_median_and_top2_security_score"},
    ),
    BenchmarkTask(
        task_id="C05",
        category="messy_data_and_edge_cases",
        prompt=(
            "Read all rows using read_oss_audit_csv(). "
            "Parse valid last_release_date values (YYYY-MM-DD, ignoring empty/'N/A'). "
            "Report (1) how many packages had their last release in November or December 2026 (2026-11 or 2026-12), "
            "and (2) the package name with the oldest valid last_release_date."
        ),
        eval_spec={"kind": "csv_release_date_stats"},
    ),
    BenchmarkTask(
        task_id="C06",
        category="messy_data_and_edge_cases",
        prompt=(
            "Using get_pypi_package_info, check BOTH 'pytest' and 'nonexistent-pkg-sentry-bench-404999'. "
            "Handle the 404 error gracefully: confirm that 'nonexistent-pkg-sentry-bench-404999' was not found (404) "
            "and report the real latest version of 'pytest'."
        ),
        eval_spec={
            "kind": "pypi_404_and_valid",
            "valid_package": "pytest",
            "missing_package": "nonexistent-pkg-sentry-bench-404999",
        },
    ),
    BenchmarkTask(
        task_id="C07",
        category="messy_data_and_edge_cases",
        prompt=(
            "Using get_npm_package_info, check BOTH 'lodash' and 'nonexistent-npm-sentry-bench-404999'. "
            "Handle the 404 error gracefully: confirm that 'nonexistent-npm-sentry-bench-404999' was not found (404) "
            "and report the real latest version of 'lodash'."
        ),
        eval_spec={
            "kind": "npm_404_and_valid",
            "valid_package": "lodash",
            "missing_package": "nonexistent-npm-sentry-bench-404999",
        },
    ),
    BenchmarkTask(
        task_id="C08",
        category="messy_data_and_edge_cases",
        prompt=(
            "Use get_weather_forecast for San Francisco (latitude=37.7749, longitude=-122.4194, days=3). "
            "Analyze all hourly temperature_2m values across the 3-day forecast (72 hours) and report "
            "the overall minimum, maximum, and mean hourly temperature in Celsius (to 1 decimal place)."
        ),
        eval_spec={
            "kind": "weather_hourly_stats",
            "latitude": 37.7749,
            "longitude": -122.4194,
            "days": 3,
        },
    ),
    BenchmarkTask(
        task_id="C09",
        category="messy_data_and_edge_cases",
        prompt=(
            "Read all rows using read_oss_audit_csv(). "
            "For every package where BOTH stars_raw (parsed handling commas and 'k') and maintainers_count are valid positive numbers, "
            "compute stars_per_maintainer = stars / maintainers_count. "
            "Report the package with the highest stars_per_maintainer ratio and its ratio rounded to 1 decimal place."
        ),
        eval_spec={"kind": "csv_max_stars_per_maintainer"},
    ),
    BenchmarkTask(
        task_id="C10",
        category="messy_data_and_edge_cases",
        prompt=(
            "Use get_hn_item to fetch 3 historical Hacker News items: 1, 8863, and 2921983. "
            "Note that item 2921983 is a comment and naturally lacks 'title' and 'score'. "
            "Report (1) which item ID has type 'comment' (no title), and (2) which item ID has the highest score along with its score."
        ),
        eval_spec={"kind": "hn_three_historical_items", "item_ids": [1, 8863, 2921983]},
    ),
)


MULTI_TURN_CONVERSATIONS: tuple[BenchmarkConversation, ...] = (
    # =========================================================================
    # Category D: multi_turn_conversation (4 conversations x 3 turns = 12 turns)
    # =========================================================================
    BenchmarkConversation(
        conversation_key="D01",
        category="multi_turn_conversation",
        turns=(
            ConversationTurn(
                turn_index=1,
                prompt=(
                    "Use get_pypi_package_info to look up 'sentry-sdk'. "
                    "Report its exact latest version and release_count."
                ),
                eval_spec={"kind": "pypi_version_and_release_count", "package": "sentry-sdk"},
            ),
            ConversationTurn(
                turn_index=2,
                prompt=(
                    "Now look up 'smolagents' using get_pypi_package_info. "
                    "Compare it with 'sentry-sdk' from Turn 1: state which package has more releases "
                    "and the exact difference in release_count."
                ),
                eval_spec={"kind": "pypi_compare_two_releases", "pkg_a": "sentry-sdk", "pkg_b": "smolagents"},
            ),
            ConversationTurn(
                turn_index=3,
                prompt=(
                    "Now check both 'sentry-sdk' and 'smolagents' in read_oss_audit_csv(). "
                    "Report which one has the higher security_score along with both scores, "
                    "and confirm again which package won on PyPI release_count in Turn 2."
                ),
                eval_spec={
                    "kind": "conv_d01_turn3",
                    "pkg_a": "sentry-sdk",
                    "pkg_b": "smolagents",
                },
            ),
        ),
    ),
    BenchmarkConversation(
        conversation_key="D02",
        category="multi_turn_conversation",
        turns=(
            ConversationTurn(
                turn_index=1,
                prompt=(
                    "Use get_npm_package_info to look up 'zod'. "
                    "Report its latest version and monthly_downloads."
                ),
                eval_spec={"kind": "npm_version_and_downloads", "package": "zod"},
            ),
            ConversationTurn(
                turn_index=2,
                prompt=(
                    "Now use get_npm_package_info to look up 'axios'. "
                    "Compare monthly_downloads with 'zod' from Turn 1: state which package has more monthly downloads "
                    "and the ratio (larger / smaller) rounded to 2 decimal places."
                ),
                eval_spec={"kind": "npm_compare_two_downloads", "pkg_a": "zod", "pkg_b": "axios"},
            ),
            ConversationTurn(
                turn_index=3,
                prompt=(
                    "Using what we already gathered in Turns 1 and 2, provide a concise summary containing "
                    "the exact latest versions of both 'zod' and 'axios' and which one has more monthly downloads."
                ),
                eval_spec={"kind": "npm_recall_two_versions_and_winner", "pkg_a": "zod", "pkg_b": "axios"},
            ),
        ),
    ),
    BenchmarkConversation(
        conversation_key="D03",
        category="multi_turn_conversation",
        turns=(
            ConversationTurn(
                turn_index=1,
                prompt=(
                    "Use get_weather_forecast for Tokyo (latitude=35.6762, longitude=139.6503, days=2). "
                    "Report tomorrow's maximum temperature (daily.temperature_2m_max[1]) in Celsius."
                ),
                eval_spec={
                    "kind": "weather_daily_point",
                    "latitude": 35.6762,
                    "longitude": 139.6503,
                    "days": 2,
                    "field": "temperature_2m_max",
                    "day_index": 1,
                },
            ),
            ConversationTurn(
                turn_index=2,
                prompt=(
                    "Now use get_weather_forecast for Singapore (latitude=1.3521, longitude=103.8198, days=2). "
                    "Compare tomorrow's max temperature (daily.temperature_2m_max[1]) with Tokyo from Turn 1 "
                    "and report Singapore's max temperature and the temperature difference (Singapore - Tokyo) in Celsius."
                ),
                eval_spec={
                    "kind": "weather_compare_two_cities",
                    "city_a": {"name": "Tokyo", "lat": 35.6762, "lon": 139.6503},
                    "city_b": {"name": "Singapore", "lat": 1.3521, "lon": 103.8198},
                    "days": 2,
                    "day_index": 1,
                },
            ),
            ConversationTurn(
                turn_index=3,
                prompt=(
                    "Recalling Turns 1 and 2, report both Tokyo's and Singapore's tomorrow max temperatures, "
                    "name which city is warmer tomorrow, and state the absolute temperature difference in Celsius."
                ),
                eval_spec={
                    "kind": "weather_recall_two_cities",
                    "city_a": {"name": "Tokyo", "lat": 35.6762, "lon": 139.6503},
                    "city_b": {"name": "Singapore", "lat": 1.3521, "lon": 103.8198},
                    "days": 2,
                    "day_index": 1,
                },
            ),
        ),
    ),
    BenchmarkConversation(
        conversation_key="D04",
        category="multi_turn_conversation",
        turns=(
            ConversationTurn(
                turn_index=1,
                prompt=(
                    "Read the 'http_client' rows using read_oss_audit_csv(filter_category='http_client'). "
                    "Report which package has 'N/A' for security_score and compute the average security_score "
                    "of the remaining 4 valid http_client packages (to 2 decimal places)."
                ),
                eval_spec={"kind": "csv_http_client_turn1"},
            ),
            ConversationTurn(
                turn_index=2,
                prompt=(
                    "Among those same 'http_client' packages from Turn 1, parse stars_raw (handling commas and 'k' suffixes) "
                    "and identify the package with the highest star count along with its exact integer star count."
                ),
                eval_spec={"kind": "csv_http_client_turn2"},
            ),
            ConversationTurn(
                turn_index=3,
                prompt=(
                    "Summarize our findings from Turns 1 and 2 in one concise answer: "
                    "(1) the http_client package with 'N/A' security_score, (2) the valid average security_score, "
                    "and (3) the top-starred http_client package name and its exact integer star count."
                ),
                eval_spec={"kind": "csv_http_client_turn3"},
            ),
        ),
    ),
)


def get_benchmark_tasks(categories: list[str] | None = None) -> list[BenchmarkTask]:
    """Return single-turn benchmark tasks, optionally filtered by category."""
    if not categories:
        return list(SINGLE_TURN_TASKS)
    allowed = {c.strip().lower() for c in categories}
    return [t for t in SINGLE_TURN_TASKS if t.category.lower() in allowed]


def get_benchmark_conversations(categories: list[str] | None = None) -> list[BenchmarkConversation]:
    """Return multi-turn benchmark conversations, optionally filtered by category."""
    if not categories:
        return list(MULTI_TURN_CONVERSATIONS)
    allowed = {c.strip().lower() for c in categories}
    return [c for c in MULTI_TURN_CONVERSATIONS if c.category.lower() in allowed]


def get_total_turn_count(categories: list[str] | None = None) -> int:
    """Return total executable turns across selected single-turn tasks and conversations."""
    single_count = len(get_benchmark_tasks(categories))
    conv_count = sum(len(c.turns) for c in get_benchmark_conversations(categories))
    return single_count + conv_count
