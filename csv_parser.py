"""
CSV Parser & Opportunity Scorer
Reads app-store data, applies the Venture Builder signal rules,
and returns the top-N ranked candidates for the LLM to analyse.

Supports both the rich UNIFIED_MARKET_DATA schema and generic CSVs.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd

# ── Thresholds (overridable via env) ──────────────────────────────────────────
BROKEN_MARKET_RATING = float(os.getenv("BROKEN_MARKET_RATING", "3.8"))
FAT_LAZY_DAYS = int(os.getenv("FAT_LAZY_DAYS", "300"))
MIN_INSTALLS = int(os.getenv("MIN_INSTALLS", "1000000"))

# ── Column aliases: map variant names → canonical ─────────────────────────────
_ALIASES: dict[str, str] = {
    "name": "title",
    "app_name": "title",
    "app_title": "title",
    "downloads": "installs",
    "installs_count": "installs",
    "score": "rating",
    "stars": "rating",
    "ratings_count": "rating_counts",
    "reviews": "rating_counts",
    "review_count": "rating_counts",
    "cat": "category",
    "revenue": "est_monthly_revenue",
    "estimated_revenue": "est_monthly_revenue",
    "monthly_revenue": "est_monthly_revenue",
    "updated": "last_updated",
    "update_date": "last_updated",
    "trending": "is_trending",
    "description": "description_snippet",
    "desc": "description_snippet",
    "snippet": "description_snippet",
}

REQUIRED = {"title", "category", "installs", "rating", "est_monthly_revenue"}

# ── Domain complexity table ────────────────────────────────────────────────────
_DOMAIN_SCORES: dict[str, int] = {
    "medical": 5, "health_and_fitness": 4, "health": 4,
    "finance": 5, "fintech": 5, "banking": 5,
    "legal": 5, "supply_chain": 5, "logistics": 4,
    "business": 4, "enterprise": 4, "security": 4,
    "hr": 4, "crm": 4, "analytics": 4, "developer_tools": 4,
    "education": 3, "productivity": 3, "travel_and_local": 3,
    "shopping": 3, "communication": 3, "navigation": 3,
    "food_and_drink": 2, "entertainment": 2, "weather": 2,
    "tools": 2, "utilities": 2, "photography": 2, "video_players": 2,
    "music_and_audio": 2, "news_and_magazines": 2, "sports": 2,
    "books_and_reference": 2, "lifestyle": 2, "social": 3,
    "maps_and_navigation": 3,
}


def _domain_complexity(category: str) -> int:
    cat = str(category).lower().replace(" ", "_").replace("&", "and")
    for key, score in _DOMAIN_SCORES.items():
        if key in cat:
            return score
    return 2


def _to_float(value, default: float = 0.0) -> float:
    try:
        # Scalar NaN / None check — avoid pd.isna on ambiguous types
        if value is None:
            return default
        s = str(value).strip()
        if s in ("", "nan", "NaN", "None", "N/A", "n/a"):
            return default
        s = s.replace(",", "").replace("$", "").replace("+", "")
        multiplier = 1.0
        upper = s.upper()
        if upper.endswith("B"):
            multiplier = 1_000_000_000; s = s[:-1]
        elif upper.endswith("M"):
            multiplier = 1_000_000; s = s[:-1]
        elif upper.endswith("K"):
            multiplier = 1_000; s = s[:-1]
        return float(s) * multiplier
    except (ValueError, TypeError):
        return default


def _opportunity_score(row: pd.Series) -> float:
    """
    Composite disruption score based on the Venture Builder signal rules:

    1. Broken Market  : low rating × high installs × high revenue  → highest weight
    2. Fat & Lazy     : stale update × high revenue                → medium weight
    3. Market Size    : log(installs) + log(revenue)               → base weight
    4. Trending bonus : 1.3× multiplier if is_trending
    """
    rating = float(row.get("rating") or 3.0)
    installs = max(float(row.get("installs") or 0), 1)
    revenue = max(float(row.get("est_monthly_revenue") or 0), 1)
    days_stale = float(row.get("days_since_update") or 0)
    is_trending = str(row.get("is_trending", "")).lower() in ("true", "1", "yes")

    # Signal 1: Broken Market — pain grows steeply below 3.8
    pain = max(0.0, BROKEN_MARKET_RATING - rating) * 4          # 0–6 range

    # Signal 2: Fat & Lazy — stale incumbents
    stale = min(days_stale / FAT_LAZY_DAYS, 2.0) * 3            # 0–6 range

    # Signal 3: Market size evidence
    market = math.log10(installs) * 1.2 + math.log10(revenue) * 1.5

    # Trending multiplier
    multiplier = 1.3 if is_trending else 1.0

    return round((pain + stale + market) * multiplier, 4)


def _signal_tags(row: pd.Series) -> list[str]:
    """Human-readable signal tags for the candidate table."""
    tags = []
    rating = float(row.get("rating") or 5.0)
    installs = float(row.get("installs") or 0)
    days = float(row.get("days_since_update") or 0)
    if rating < BROKEN_MARKET_RATING and installs > 5_000_000:
        tags.append("🔴 BROKEN MARKET")
    if days > FAT_LAZY_DAYS:
        tags.append("💤 FAT & LAZY")
    growth = str(row.get("growth_tag", "")).strip()
    if growth:
        tags.append(growth)
    return tags


def load_and_score(csv_path: str | Path, top_n: int = 5, min_installs: int = MIN_INSTALLS) -> pd.DataFrame:
    """Load CSV → normalise → score → return top_n candidates."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    # Normalise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Only apply alias if target doesn't already exist (avoids duplicate columns)
    safe_renames = {
        k: v for k, v in _ALIASES.items()
        if k in df.columns and v not in df.columns
    }
    df.rename(columns=safe_renames, inplace=True)

    # Check required columns
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}\n"
            f"Present columns: {sorted(df.columns.tolist())}"
        )

    # Parse numeric fields — use pd.to_numeric for already-numeric cols,
    # custom _to_float only for object (string) cols that may contain "1.2M" formatting
    for col in ("installs", "rating", "est_monthly_revenue", "price", "iap_price",
                "rating_counts", "days_since_update", "trending_score", "app_age_months"):
        if col not in df.columns:
            continue
        if df[col].dtype == object:
            df[col] = df[col].apply(_to_float)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["rating"] = df["rating"].fillna(3.0).clip(1.0, 5.0)
    df["installs"] = df["installs"].fillna(0)
    df["est_monthly_revenue"] = df["est_monthly_revenue"].fillna(0)
    df["days_since_update"] = df.get("days_since_update", pd.Series(0, index=df.index)).fillna(0)

    if "description_snippet" not in df.columns:
        df["description_snippet"] = ""
    if "app_id" not in df.columns:
        df["app_id"] = df["title"].str.lower().str.replace(" ", ".")
    # Always recompute revenue_fmt from est_monthly_revenue (monthly figure)
    df["revenue_fmt"] = df["est_monthly_revenue"].apply(
        lambda x: (
            f"${x/1e9:.1f}B/mo" if x >= 1e9
            else f"${x/1e6:.1f}M/mo" if x >= 1e6
            else f"${x/1e3:.0f}K/mo"
        )
    )

    df["domain_complexity"] = df["category"].apply(_domain_complexity)
    df["opportunity_score"] = df.apply(_opportunity_score, axis=1)
    df["signal_tags"] = df.apply(lambda r: ", ".join(_signal_tags(r)) or "—", axis=1)

    if min_installs > 0:
        df = df[df["installs"] >= min_installs]

    return df.sort_values("opportunity_score", ascending=False).head(top_n).reset_index(drop=True)


def to_context_blocks(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows to clean dicts for the LLM prompt."""
    records = []
    for _, row in df.iterrows():
        records.append({
            "app_id": row.get("app_id", ""),
            "title": row.get("title", ""),
            "description_snippet": str(row.get("description_snippet", ""))[:500],
            "category": row.get("category", ""),
            "developer": row.get("developer", "N/A"),
            "installs": int(row.get("installs", 0)),
            "rating": round(float(row.get("rating", 0)), 3),
            "rating_counts": int(row.get("rating_counts", 0)) if "rating_counts" in row else "N/A",
            "price": row.get("price", 0),
            "iap_price": row.get("iap_price", "N/A"),
            "est_monthly_revenue": round(float(row.get("est_monthly_revenue", 0)), 2),
            "revenue_fmt": row.get("revenue_fmt", "N/A"),
            "days_since_update": int(row.get("days_since_update", 0)),
            "app_age_months": row.get("app_age_months", "N/A"),
            "growth_tag": row.get("growth_tag", ""),
            "is_trending": row.get("is_trending", False),
            "trending_score": row.get("trending_score", 0),
            "domain_complexity": int(row.get("domain_complexity", 2)),
            "opportunity_score": float(row.get("opportunity_score", 0)),
            "signal_tags": row.get("signal_tags", ""),
        })
    return records


# ── Batch helpers ──────────────────────────────────────────────────────────────
# Only these columns are sent to the LLM in batch mode — keeps prompts tight
_BATCH_CORE_COLS = [
    "app_id", "title", "category", "rating", "est_monthly_revenue",
    "days_since_update", "description_snippet", "iap_price",
    "installs", "revenue_fmt", "signal_tags",
]


def load_filtered(
    csv_path: str | Path,
    min_revenue: float = 1_000.0,
    max_rating:  float = 4.2,
) -> list[dict]:
    """
    Batch-mode loader: returns ALL rows that pass the quality filter.

    Filter (AND):
      • est_monthly_revenue > min_revenue   validated market with spend
      • rating             < max_rating     pain signal — room to disrupt

    Returns lean context dicts (core columns only), sorted by descending
    revenue so the highest-opportunity apps are processed first.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    # normalise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    safe_renames = {
        k: v for k, v in _ALIASES.items()
        if k in df.columns and v not in df.columns
    }
    df.rename(columns=safe_renames, inplace=True)

    # parse numerics
    for col in ("rating", "est_monthly_revenue", "installs",
                "days_since_update", "iap_price"):
        if col not in df.columns:
            continue
        if df[col].dtype == object:
            df[col] = df[col].apply(_to_float)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["rating"]              = df["rating"].fillna(3.0).clip(1.0, 5.0)
    df["est_monthly_revenue"] = df.get(
        "est_monthly_revenue", pd.Series(0.0, index=df.index)
    ).fillna(0.0)

    if "description_snippet" not in df.columns:
        df["description_snippet"] = ""
    if "app_id" not in df.columns:
        df["app_id"] = df["title"].str.lower().str.replace(" ", ".", regex=False)

    df["revenue_fmt"] = df["est_monthly_revenue"].apply(
        lambda x: (
            f"${x/1e9:.1f}B/mo" if x >= 1e9
            else f"${x/1e6:.1f}M/mo" if x >= 1e6
            else f"${x/1e3:.0f}K/mo"
        )
    )
    df["signal_tags"] = df.apply(lambda r: ", ".join(_signal_tags(r)) or "—", axis=1)

    # apply quality filter
    mask = (df["est_monthly_revenue"] > min_revenue) & (df["rating"] < max_rating)
    df   = df[mask].sort_values("est_monthly_revenue", ascending=False)

    # build lean context dicts
    records: list[dict] = []
    for _, row in df.iterrows():
        rec: dict = {}
        for col in _BATCH_CORE_COLS:
            val = row.get(col, "N/A")
            if col in ("rating", "est_monthly_revenue", "installs", "days_since_update"):
                try:
                    val = round(float(val), 2)
                except (TypeError, ValueError):
                    val = 0.0
            rec[col] = val
        records.append(rec)

    return records
