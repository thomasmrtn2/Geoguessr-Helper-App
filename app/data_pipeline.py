"""Data ingestion utilities for GeoGuessr duel exports."""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import pandas as pd

from geo_utils import add_country_code_from_latlon
from stats import build_aggregates, save_precomputed_stats

RawJson = Dict[str, Any] | list[dict[str, Any]]
GameList = list[dict[str, Any]]

# Optional override; otherwise auto-detected or read from GEOGUESSR_PLAYER_ID.
MY_PLAYER_ID: str = ""
MIN_GAMES_FOR_INFERENCE = 5

COUNTRY_NORMALIZATION = {
    "gf": "fr",
    "gp": "fr",
    "mq": "fr",
    "re": "fr",
    "yt": "fr",
    "mf": "fr",
    "bl": "fr",
    "aw": "nl",
    "cw": "nl",
    "sx": "nl",
    "bq": "nl",
    "gi": "gb",
    "pn": "gb",
    "gg": "gb",
    "je": "gb",
    "im": "gb",
}


def load_raw_json(path: str) -> RawJson:
    """Load a raw JSON export from ``path``."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_games(raw: RawJson) -> GameList:
    """Normalize raw JSON into a list of game payloads."""

    def _valid_games(items: Iterable[Any]) -> GameList:
        return [
            item
            for item in items
            if isinstance(item, dict) and item
        ]

    if isinstance(raw, dict):
        return _valid_games(raw.values())
    if isinstance(raw, list):
        return _valid_games(raw)
    return []


def build_games_dataframe(games_raw: GameList, my_player_id: str | None = None) -> pd.DataFrame:
    """Return a DataFrame with one row per game."""
    my_player_id = my_player_id or _resolve_player_id(games_raw)
    records: list[dict[str, Any]] = []
    for game in games_raw:
        if not isinstance(game, dict):
            continue

        try:
            my_team, opponent_team, my_player = _find_my_context(game, my_player_id)
        except ValueError:
            continue

        options = _ensure_mapping(game.get("options"))
        result = _ensure_mapping(game.get("result"))
        rounds = _ensure_list(game.get("rounds"))

        game_id = game.get("gameId")
        winning_team_id = result.get("winningTeamId")
        winner = _derive_winner(result, winning_team_id, my_team.get("id"))

        records.append(
            {
                "game_id": game_id,
                "date": _extract_round_date(rounds),
                "map_name": _safe_get(options, "map", "name"),
                "mode": options.get("competitiveGameMode"),
                "is_rated": options.get("isRated"),
                "is_team_duels": options.get("isTeamDuels", False),
                "winning_team_id": winning_team_id,
                "winner": winner,
                "rounds_played": len(rounds),
                "my_country_code": _normalize_country_code(my_player.get("countryCode")),
                "op_country_code": _normalize_country_code(_first_country_code(opponent_team)),
            }
        )

    return pd.DataFrame.from_records(records)


def build_rounds_dataframe(games_raw: GameList, my_player_id: str | None = None) -> pd.DataFrame:
    """Return a DataFrame with one row per round across every game."""
    my_player_id = my_player_id or _resolve_player_id(games_raw)
    rows: list[dict[str, Any]] = []
    for game in games_raw:
        if not isinstance(game, dict):
            continue

        try:
            my_team, opponent_team, my_player = _find_my_context(game, my_player_id)
        except ValueError:
            continue

        opponent_player = _first_player(opponent_team) if opponent_team else {}
        options = _ensure_mapping(game.get("options"))
        rounds = _ensure_list(game.get("rounds"))

        my_guesses = _by_round_number(_ensure_list(my_player.get("guesses")))
        my_round_results = _by_round_number(_ensure_list(my_team.get("roundResults")))

        opponent_guesses = _by_round_number(_ensure_list(opponent_player.get("guesses"))) if opponent_player else {}
        opponent_round_results = _by_round_number(_ensure_list(opponent_team.get("roundResults"))) if opponent_team else {}

        for round_info in rounds:
            if not isinstance(round_info, dict):
                continue

            round_number = round_info.get("roundNumber")
            panorama = _ensure_mapping(round_info.get("panorama"))
            my_guess = my_guesses.get(round_number)
            if not my_guess:
                continue

            op_guess = opponent_guesses.get(round_number, {}) if opponent_player else {}
            my_rr = my_round_results.get(round_number, {})
            op_rr = opponent_round_results.get(round_number, {}) if opponent_team else {}
            my_guess_time_value = _compute_guess_time_seconds(
                round_info.get("startTime"),
                my_guess.get("created"),
            )

            damage_dealt = my_rr.get("damageDealt")
            damage_received = op_rr.get("damageDealt")

            rows.append(
                {
                    "game_id": game.get("gameId"),
                    "round_number": round_number,
                    "real_country_code": _normalize_country_code(panorama.get("countryCode")),
                    "real_lat": panorama.get("lat"),
                    "real_lng": panorama.get("lng"),
                    "my_lat": my_guess.get("lat"),
                    "my_lng": my_guess.get("lng"),
                    "my_distance_m": my_guess.get("distance"),
                    "my_score": my_guess.get("score"),
                    "my_guess_time": my_guess_time_value,
                    "op_lat": op_guess.get("lat"),
                    "op_lng": op_guess.get("lng"),
                    "op_distance_m": op_guess.get("distance"),
                    "op_score": op_guess.get("score"),
                    "my_health_before": my_rr.get("healthBefore"),
                    "my_health_after": my_rr.get("healthAfter"),
                    "damage_dealt_by_me": damage_dealt,
                    "damage_received": damage_received,
                    "round_won": (
                        bool(damage_dealt > damage_received)
                        if damage_dealt is not None and damage_received is not None
                        else None
                    ),
                    "round_start_time": round_info.get("startTime"),
                    "round_end_time": round_info.get("endTime"),
                    "map_name": _safe_get(options, "map", "name"),
                    "mode": options.get("competitiveGameMode"),
                }
            )

    rounds_df = pd.DataFrame.from_records(rows)
    if rounds_df.empty:
        return rounds_df

    rounds_df = add_country_code_from_latlon(
        rounds_df,
        lat_col="my_lat",
        lon_col="my_lng",
        target_col="guessed_country_code",
    )

    # Backfill missing real_country_code using official panorama coordinates when available
    if {"real_lat", "real_lng"}.issubset(rounds_df.columns):
        missing_real = rounds_df["real_country_code"].isna()
        coords_available = rounds_df["real_lat"].notna() & rounds_df["real_lng"].notna()
        fill_mask = missing_real & coords_available
        if fill_mask.any():
            recovered = add_country_code_from_latlon(
                rounds_df.loc[fill_mask],
                lat_col="real_lat",
                lon_col="real_lng",
                target_col="real_country_code",
            )
            rounds_df.loc[fill_mask, "real_country_code"] = recovered["real_country_code"]

    rounds_df["real_country_code"] = rounds_df["real_country_code"].apply(_normalize_country_code)
    rounds_df["guessed_country_code"] = rounds_df["guessed_country_code"].apply(_normalize_country_code)
    rounds_df["is_correct_country"] = _compute_is_correct(rounds_df)
    return rounds_df


def save_dataframes(games_df: pd.DataFrame, rounds_df: pd.DataFrame, output_dir: str) -> None:
    """Persist dataframes to ``output_dir`` as CSV files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    games_df.to_csv(output_path / "games.csv", index=False, encoding="utf-8")
    rounds_df.to_csv(output_path / "rounds.csv", index=False, encoding="utf-8")


def save_stats(aggregates: dict[str, pd.DataFrame], stats_path: str) -> None:
    """Persist aggregated metrics to a Parquet file."""
    save_precomputed_stats(aggregates, stats_path)


def main(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the pipeline incrementally and return current DataFrames. """
    return main_incremental(path)


def main_incremental(
    raw_path: str,
    games_csv: str = "data_processed/games.csv",
    rounds_csv: str = "data_processed/rounds.csv",
    stats_parquet: str = "data_processed/stats.parquet",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process only new games from raw JSON and persist merged CSVs."""

    existing_games = pd.read_csv(games_csv) if Path(games_csv).exists() else pd.DataFrame()
    existing_rounds = pd.read_csv(rounds_csv) if Path(rounds_csv).exists() else pd.DataFrame()
    existing_ids = set(existing_games["game_id"].unique()) if not existing_games.empty else set()

    raw = load_raw_json(raw_path)
    games_raw = normalize_games(raw)
    my_player_id = _resolve_player_id(games_raw, min_games=MIN_GAMES_FOR_INFERENCE)
    new_games_raw = [g for g in games_raw if g.get("gameId") not in existing_ids]

    new_games_df = (
        build_games_dataframe(new_games_raw, my_player_id) if new_games_raw else pd.DataFrame(columns=existing_games.columns)
    )
    new_rounds_df = (
        build_rounds_dataframe(new_games_raw, my_player_id)
        if new_games_raw
        else pd.DataFrame(columns=existing_rounds.columns)
    )

    games_df = (
        pd.concat([existing_games, new_games_df], ignore_index=True)
        if not new_games_df.empty
        else existing_games.copy()
    )
    rounds_df = (
        pd.concat([existing_rounds, new_rounds_df], ignore_index=True)
        if not new_rounds_df.empty
        else existing_rounds.copy()
    )

    if not games_df.empty:
        games_df = games_df.drop_duplicates(subset=["game_id"], keep="last")
    if not rounds_df.empty:
        rounds_df = rounds_df.drop_duplicates(subset=["game_id", "round_number"], keep="last")
        if "guessed_country_code" not in rounds_df.columns:
            rounds_df = add_country_code_from_latlon(
                rounds_df, lat_col="my_lat", lon_col="my_lng", target_col="guessed_country_code"
            )
        else:
            if "my_lat" in rounds_df.columns and "my_lng" in rounds_df.columns:
                missing_guess = rounds_df["guessed_country_code"].isna() | (rounds_df["guessed_country_code"] == "-99")
                if missing_guess.any():
                    recomputed = add_country_code_from_latlon(
                        rounds_df.loc[missing_guess],
                        lat_col="my_lat",
                        lon_col="my_lng",
                        target_col="guessed_country_code",
                    )
                    rounds_df.loc[missing_guess, "guessed_country_code"] = recomputed["guessed_country_code"]

        if "real_country_code" not in rounds_df.columns:
            rounds_df["real_country_code"] = pd.NA

        if {"real_lat", "real_lng"}.issubset(rounds_df.columns):
            missing_real = rounds_df["real_country_code"].isna()
            coords_available = rounds_df["real_lat"].notna() & rounds_df["real_lng"].notna()
            fill_mask = missing_real & coords_available
            if fill_mask.any():
                recovered_real = add_country_code_from_latlon(
                    rounds_df.loc[fill_mask],
                    lat_col="real_lat",
                    lon_col="real_lng",
                    target_col="real_country_code",
                )
                rounds_df.loc[fill_mask, "real_country_code"] = recovered_real["real_country_code"]

        rounds_df["real_country_code"] = rounds_df["real_country_code"].apply(_normalize_country_code)
        rounds_df["guessed_country_code"] = rounds_df["guessed_country_code"].apply(_normalize_country_code)
        rounds_df["is_correct_country"] = _compute_is_correct(rounds_df)

    save_dataframes(games_df, rounds_df, Path(games_csv).parent.as_posix())
    aggregates = build_aggregates(games_df, rounds_df)
    save_stats(aggregates, stats_parquet)
    return games_df, rounds_df


def _find_my_context(
    game: Mapping[str, Any], my_player_id: str
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None, Mapping[str, Any]]:
    teams = _ensure_list(game.get("teams"))
    for team in teams:
        players = _ensure_list(team.get("players"))
        for player in players:
            if player.get("playerId") == my_player_id:
                opponent_team = next((t for t in teams if t is not team), None)
                return team, opponent_team, player
    raise ValueError(f"Player ID {my_player_id} was not found in game {game.get('gameId')}.")


def _first_player(team: Mapping[str, Any] | None) -> dict[str, Any] | None:
    players = _ensure_list((team or {}).get("players"))
    player = players[0] if players and isinstance(players[0], dict) else None
    return player


def _first_country_code(team: Mapping[str, Any] | None) -> str | None:
    player = _first_player(team)
    return player.get("countryCode") if player else None


def _resolve_player_id(games_raw: GameList, min_games: int = MIN_GAMES_FOR_INFERENCE) -> str:
    """Return player ID from env/override or infer from games."""
    env_player_id = os.getenv("GEOGUESSR_PLAYER_ID", "").strip()
    configured_id = MY_PLAYER_ID.strip() if MY_PLAYER_ID else ""
    candidate = env_player_id or configured_id
    if candidate:
        return candidate

    inferred = _infer_player_id(games_raw, min_games=min_games)
    if not inferred:
        raise ValueError(
            f"Impossible de trouver automatiquement ton playerId. "
            f"Charge au moins {min_games} parties avec le meme joueur ou definis GEOGUESSR_PLAYER_ID."
        )
    return inferred


def _infer_player_id(games_raw: GameList, min_games: int) -> str | None:
    """Pick most frequent playerId across games if unambiguous."""
    counts: Counter[str] = Counter()
    for game in games_raw:
        teams = _ensure_list((game or {}).get("teams"))
        game_player_ids = {
            player.get("playerId")
            for team in teams
            for player in _ensure_list(team.get("players"))
            if isinstance(player, Mapping) and player.get("playerId")
        }
        counts.update(game_player_ids)

    if not counts:
        return None

    top_id, top_count = counts.most_common(1)[0]
    if top_count < min_games:
        return None

    if len(counts) > 1 and counts.most_common(2)[1][1] == top_count:
        return None

    return top_id


def _ensure_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _ensure_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _extract_round_date(rounds: Sequence[Any]) -> Any:
    first_round = rounds[0] if rounds and isinstance(rounds[0], dict) else None
    return first_round.get("startTime") if first_round else None


def _derive_winner(result: Mapping[str, Any], winning_team_id: Any, my_team_id: Any) -> str | None:
    if result.get("isDraw"):
        return "draw"
    if winning_team_id is None:
        return None
    if my_team_id and winning_team_id == my_team_id:
        return "me"
    return "opponent"


def _by_round_number(items: Iterable[Any]) -> dict[Any, dict[str, Any]]:
    indexed: dict[Any, dict[str, Any]] = {}
    for item in items:
        if isinstance(item, dict):
            round_number = item.get("roundNumber")
            if round_number is not None:
                indexed[round_number] = item
    return indexed


def _compute_guess_time_seconds(start_time: Any, guess_time: Any) -> float | None:
    start_dt = _parse_iso_datetime(start_time)
    guess_dt = _parse_iso_datetime(guess_time)
    if start_dt is None or guess_dt is None:
        return None
    return (guess_dt - start_dt).total_seconds()


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    except (ValueError, TypeError):
        return None


def _normalize_country_code(value: Any) -> str | None:
    if value is None:
        return None
    if pd.isna(value):
        return None
    code = str(value).strip().lower()
    if not code or code in {"<na>", "na", "nan"}:
        return None
    return COUNTRY_NORMALIZATION.get(code, code)


def _compute_is_correct(df: pd.DataFrame) -> pd.Series:
    real = df.get("real_country_code")
    guessed = df.get("guessed_country_code")
    if real is None or guessed is None:
        return pd.Series([False] * len(df), index=df.index)
    real_norm = real.apply(_normalize_country_code)
    guessed_norm = guessed.apply(_normalize_country_code)
    return real_norm.notna() & guessed_norm.notna() & (real_norm == guessed_norm)


if __name__ == "__main__":
    RAW_PATH = "data_raw/export.json"
    games_dataframe, rounds_dataframe = main(RAW_PATH)
    print(games_dataframe.head())
    print(rounds_dataframe.head())
    save_dataframes(games_dataframe, rounds_dataframe, "data_processed")
