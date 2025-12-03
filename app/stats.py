"""Analytics helpers for GeoGuessr duel statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import pycountry

def load_games(path: str) -> pd.DataFrame:
    """Load the games CSV located at ``path``."""
    return pd.read_csv(Path(path))


def load_rounds(path: str) -> pd.DataFrame:
    """Load the rounds CSV located at ``path``."""
    return pd.read_csv(Path(path))


def country_summary(rounds_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-country performance metrics."""
    base_columns = [
        "country_code",
        "country_iso3",
        "country_name",
        "games_played",
        "rounds_played",
        "correct_rounds",
        "correct_country_pct",
        "round_win_rate",
        "avg_score",
        "avg_distance_m",
        "avg_guess_time",
        "total_damage_dealt",
        "total_damage_received",
        "damage_dealt_per_round",
        "damage_received_per_round"
    ]
    if rounds_df.empty:
        return pd.DataFrame(columns=base_columns)

    df = rounds_df.copy()
    country_col = "real_country_code" if "real_country_code" in df.columns else "true_country_code"
    if country_col in df.columns:
        df[country_col] = df[country_col].astype("string")
    else:
        df[country_col] = pd.Series(pd.NA, index=df.index, dtype="string")
    df["real_country_code"] = df[country_col]
    if "is_correct_country" in df.columns:
        df["is_correct_country"] = df["is_correct_country"].fillna(False).astype(bool)
    else:
        df["is_correct_country"] = False

    numeric_cols = [
        "my_score",
        "my_distance_m",
        "my_guess_time",
        "damage_dealt_by_me",
        "damage_received",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    grouped = (
        df.groupby("real_country_code", dropna=False)
        .agg(
            games_played=("game_id", pd.Series.nunique),
            rounds_played=("round_number", "count"),
            correct_rounds=("is_correct_country", "sum"),
            round_win_rate=("round_won", "mean") if "round_won" in df.columns else ("is_correct_country", "mean"),
            avg_score=("my_score", "mean"),
            avg_distance_m=("my_distance_m", "mean"),
            avg_guess_time=("my_guess_time", "mean"),
            total_damage_dealt=("damage_dealt_by_me", "sum"),
            total_damage_received=("damage_received", "sum"),
        )
        .reset_index()
        .rename(columns={"real_country_code": "country_code"})
    )

    grouped["round_win_rate"] = grouped["round_win_rate"].round(2)

    grouped["correct_country_pct"] = grouped.apply(
        lambda row: (row["correct_rounds"] / row["rounds_played"] * 100) if row["rounds_played"] else 0.0,
        axis=1,
    ).round(2)

    grouped["country_iso3"] = grouped["country_code"].apply(_iso2_to_iso3)
    grouped["country_name"] = grouped["country_code"].apply(_iso2_to_name)

    grouped["damage_dealt_per_round"] = grouped["total_damage_dealt"] / grouped["rounds_played"]
    grouped["damage_received_per_round"] = grouped["total_damage_received"] / grouped["rounds_played"]

    return grouped[base_columns]


def top_countries(rounds_df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return the top ``n`` countries by correct-country percentage."""
    summary = country_summary(rounds_df)
    if summary.empty:
        return summary
    return summary.sort_values("correct_country_pct", ascending=False).head(n).reset_index(drop=True)


def bottom_countries(rounds_df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return the bottom ``n`` countries by correct-country percentage."""
    summary = country_summary(rounds_df)
    if summary.empty:
        return summary
    return summary.sort_values("correct_country_pct", ascending=True).head(n).reset_index(drop=True)


def country_confusion(rounds_df: pd.DataFrame) -> pd.DataFrame:
    """Return counts of mis-guessed (real vs guessed) country pairs."""
    country_col = "real_country_code" if "real_country_code" in rounds_df.columns else "true_country_code"
    if "guessed_country_code" not in rounds_df.columns or country_col not in rounds_df.columns:
        return pd.DataFrame(columns=["real_country_code", "guessed_country_code", "count"])

    df = rounds_df.copy()
    df = df[df[country_col] != df["guessed_country_code"]]
    confusion = (
        df.groupby([country_col, "guessed_country_code"])
        .size()
        .reset_index(name="count")
        .rename(columns={country_col: "real_country_code"})
        .sort_values("count", ascending=False)
    )
    return confusion


def score_timeseries(rounds_df: pd.DataFrame) -> pd.DataFrame:
    """Return daily aggregates of score and distance."""
    if rounds_df.empty:
        return pd.DataFrame(columns=["avg_score_per_day", "avg_distance_per_day", "rounds_played_per_day"])

    df = rounds_df.copy()
    df["round_date"] = pd.to_datetime(df["round_start_time"]).dt.normalize()

    timeseries = (
        df.groupby("round_date")
        .agg(
            avg_score_per_day=("my_score", "mean"),
            avg_distance_per_day=("my_distance_m", "mean"),
            rounds_played_per_day=("round_number", "count"),
        )
        .sort_index()
    )

    return timeseries


def duels_summary(games_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize duel-level performance."""
    total_games = len(games_df)
    wins = (games_df["winner"] == "me").sum()
    losses = games_df["winner"].isin(["op", "opponent"]).sum()
    win_rate = (wins / total_games) * 100 if total_games else 0.0
    rated_games = games_df["is_rated"].sum()
    team_games = games_df["is_team_duels"].sum()

    summary = pd.DataFrame(
        {
            "total_games": [total_games],
            "wins": [wins],
            "losses": [losses],
            "win_rate": [win_rate],
            "rated_games": [rated_games],
            "team_games": [team_games],
        }
    )
    return summary


def detailed_round_stats(rounds_df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for round-level numeric fields."""
    metrics: Sequence[str] = (
        "my_distance_m",
        "my_score",
        "my_guess_time",
        "damage_dealt_by_me",
        "damage_received",
    )
    existing = [metric for metric in metrics if metric in rounds_df.columns]
    if not existing:
        return pd.DataFrame()
    stats = rounds_df[existing].describe().transpose()
    return stats


def build_country_totals(rounds_df: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute country metrics across modes and maps."""
    base_columns = [
        "mode",
        "map_name",
        "country_code",
        "country_iso3",
        "country_name",
        "games_played",
        "rounds_played",
        "correct_rounds",
        "correct_country_pct",
        "round_win_rate",
        "avg_score",
        "avg_distance_m",
        "avg_guess_time",
        "total_damage_dealt",
        "total_damage_received",
    ]
    if rounds_df.empty:
        return pd.DataFrame(columns=base_columns)

    df = rounds_df.copy()
    country_col = "real_country_code" if "real_country_code" in df.columns else "true_country_code"
    df[country_col] = df.get(country_col, pd.Series(pd.NA, index=df.index, dtype="string")).astype("string")
    df["real_country_code"] = df[country_col]
    if "is_correct_country" in df.columns:
        df["is_correct_country"] = (
            df["is_correct_country"]
            .replace({"True": True, "False": False, "true": True, "false": False})
            .fillna(False)
            .astype(bool)
        )
    else:
        df["is_correct_country"] = False

    for col in ["mode", "map_name"]:
        df[col] = df.get(col, pd.Series(pd.NA, index=df.index, dtype="string")).astype("string")
        df[col] = df[col].fillna("Unknown")

    numeric_cols = [
        "my_score",
        "my_distance_m",
        "my_guess_time",
        "damage_dealt_by_me",
        "damage_received",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    grouped = (
        df.groupby(["mode", "map_name", "real_country_code"], dropna=False)
        .agg(
            games_played=("game_id", pd.Series.nunique),
            rounds_played=("round_number", "count"),
            correct_rounds=("is_correct_country", "sum"),
            round_win_rate=("round_won", "mean") if "round_won" in df.columns else ("is_correct_country", "mean"),
            avg_score=("my_score", "mean"),
            avg_distance_m=("my_distance_m", "mean"),
            avg_guess_time=("my_guess_time", "mean"),
            total_damage_dealt=("damage_dealt_by_me", "sum"),
            total_damage_received=("damage_received", "sum"),
        )
        .reset_index()
        .rename(columns={"real_country_code": "country_code"})
    )

    grouped["correct_country_pct"] = grouped.apply(
        lambda row: (row["correct_rounds"] / row["rounds_played"] * 100) if row["rounds_played"] else 0.0,
        axis=1,
    )

    grouped["country_iso3"] = grouped["country_code"].apply(_iso2_to_iso3)
    grouped["country_name"] = grouped["country_code"].apply(_iso2_to_name)

    return grouped[base_columns]


def build_score_timeseries(rounds_df: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute per-day score aggregates per mode/map."""
    columns = [
        "mode",
        "map_name",
        "round_date",
        "avg_score_per_day",
        "avg_distance_per_day",
        "rounds_played_per_day",
    ]
    if rounds_df.empty:
        return pd.DataFrame(columns=columns)

    df = rounds_df.copy()
    df["round_date"] = pd.to_datetime(df["round_start_time"]).dt.normalize()
    for col in ["mode", "map_name"]:
        df[col] = df.get(col, pd.Series(pd.NA, index=df.index, dtype="string")).astype("string")
        df[col] = df[col].fillna("Unknown")

    timeseries = (
        df.groupby(["mode", "map_name", "round_date"], dropna=False)
        .agg(
            avg_score_per_day=("my_score", "mean"),
            avg_distance_per_day=("my_distance_m", "mean"),
            rounds_played_per_day=("round_number", "count"),
        )
        .reset_index()
    )

    return timeseries[columns]


def build_aggregates(games_df: pd.DataFrame, rounds_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate all pre-computed analytics tables."""
    return {
        "country_summary": build_country_totals(rounds_df),
        "score_timeseries": build_score_timeseries(rounds_df),
        "duels_summary": duels_summary(games_df),
    }


def save_precomputed_stats(aggregates: dict[str, pd.DataFrame], path: str) -> None:
    """Persist pre-computed stats to a Parquet file."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    if not aggregates:
        pd.DataFrame().to_parquet(path_obj)
        return
    stacked = pd.concat(
        {name: df.reset_index(drop=True) for name, df in aggregates.items()},
        names=["table", "row"],
    )
    stacked.to_parquet(path_obj)


def load_precomputed_stats(path: str) -> dict[str, pd.DataFrame]:
    """Load aggregated stats saved by :func:`save_precomputed_stats`."""
    path_obj = Path(path)
    if not path_obj.exists():
        return {}
    combined = pd.read_parquet(path_obj)
    if combined.empty:
        return {}

    if isinstance(combined.index, pd.MultiIndex) and "table" in combined.index.names:
        frames = {}
        for table in combined.index.get_level_values("table").unique():
            frames[str(table)] = combined.xs(table, level="table").reset_index(drop=True)
        return frames

    if "table" in combined.columns:
        frames = {}
        for table, frame in combined.groupby("table"):
            frames[str(table)] = frame.drop(columns=["table"]).reset_index(drop=True)
        return frames

    return {"default": combined.reset_index(drop=True)}


def debug_country_accuracy(rounds_df: pd.DataFrame, code: str, n: int = 20) -> None:
    """Print debugging information for country accuracy issues."""
    if rounds_df.empty:
        print("Rounds DataFrame is empty.")
        return
    code_lower = str(code).strip().lower()
    subset = rounds_df[rounds_df["real_country_code"].astype("string").str.lower() == code_lower]
    print(f"Total rounds for country '{code_lower}': {len(subset)}")
    if subset.empty:
        return
    print("Guessed country distribution:")
    print(subset["guessed_country_code"].value_counts(dropna=False))
    print("Sample rows:")
    print(
        subset[
            [
                "real_country_code",
                "guessed_country_code",
                "real_lat",
                "real_lng",
                "my_lat",
                "my_lng",
                "my_distance_m",
                "my_score",
            ]
        ].head(n)
    )

def _iso2_to_iso3(code: str | None) -> str | None:
    """Convert ISO2 to ISO3, handling missing values and NA-like strings."""
    if code is None or pd.isna(code):
        return None

    code_str = str(code).strip()
    if not code_str or code_str.lower() in {"<na>", "na", "nan"}:
        return None

    try:
        country = pycountry.countries.get(alpha_2=code_str.upper())
        if country is None:
            return None
        return country.alpha_3
    except Exception:
        return None


def _iso2_to_name(code: str | None) -> str:
    """Convert ISO2 code to country name; handles missing values safely."""
    if code is None or pd.isna(code):
        return ""

    code_str = str(code).strip()
    if not code_str or code_str.lower() in {"<na>", "na", "nan"}:
        return ""

    try:
        country = pycountry.countries.get(alpha_2=code_str.upper())
        if country is None:
            return ""
        return country.name
    except Exception:
        return ""

