"""Streamlit dashboard for GeoGuessr duel analytics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd
import plotly.express as px
import pycountry
import streamlit as st

from data_pipeline import (
    build_games_dataframe,
    build_rounds_dataframe,
    load_raw_json,
    main,
    normalize_games,
    save_dataframes,
    main_incremental,
)
from stats import (
    country_confusion,
    country_summary,
    detailed_round_stats,
    duels_summary,
    load_games,
    load_rounds,
    score_timeseries,
)
from geo_utils import get_world_geojson


def iso2_to_country_name(code: str | None) -> str:
    if code is None or pd.isna(code):
        return ""
    code_str = str(code).strip()
    if not code_str or code_str.lower() in {"<na>", "na", "nan"}:
        return ""
    country = pycountry.countries.get(alpha_2=code_str.upper())
    return country.name if country else code_str.upper()


def format_summary_table(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Return a styler with consistent formatting for summary tables."""
    return df.style.format(
        {
            "correct_country_pct": lambda v: f"{v:.0f}%" if pd.notna(v) else "",
            "round_win_rate": lambda v: f"{(v * 100):.0f}%" if pd.notna(v) else "",
            "avg_score": "{:.0f}",
            "avg_distance_km": "{:.0f}",
            "avg_guess_time": "{:.0f}",
            "damage_dealt_per_round" : "{:.0f}",
            "damage_received_per_round" : "{:.0f}"
        }
    )


def format_rank_table(df: pd.DataFrame, ranking_column: str, color: str, display_cols: list[str]) -> pd.io.formats.style.Styler:
    """Format and highlight ranking tables."""
    fmt = {
        "correct_country_pct": lambda v: f"{v:.0f}%" if pd.notna(v) else "",
        "avg_score": "{:.0f}",
        "avg_distance_km": "{:.0f}",
        "damage_received_per_round": "{:.0f}"
    }
    styler = df[display_cols].style.format(fmt)
    if ranking_column in display_cols:
        styler = styler.set_properties(subset=[ranking_column], **{"background-color": color})
    return styler



def load_processed_dataframe(loader, path: str) -> pd.DataFrame:
    """Safely load a processed CSV, returning an empty DataFrame on failure."""
    try:
        return loader(path)
    except (FileNotFoundError, ValueError, OSError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_data_cached(games_meta, rounds_meta) -> tuple[pd.DataFrame, pd.DataFrame]:
    games_path = Path("data_processed/games.csv")
    rounds_path = Path("data_processed/rounds.csv")
    if games_path.exists() and rounds_path.exists():
        games_df = pd.read_csv(games_path)
        rounds_df = pd.read_csv(rounds_path)
        return games_df, rounds_df
    return pd.DataFrame(), pd.DataFrame()


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    games_path = Path("data_processed/games.csv")
    rounds_path = Path("data_processed/rounds.csv")
    games_meta = games_path.stat().st_mtime if games_path.exists() else None
    rounds_meta = rounds_path.stat().st_mtime if rounds_path.exists() else None
    return load_data_cached(games_meta, rounds_meta)


@st.cache_data(show_spinner=False)
def compute_summary(rounds_df: pd.DataFrame) -> pd.DataFrame:
    return country_summary(rounds_df) if not rounds_df.empty else pd.DataFrame()


def ensure_distance_columns(df: pd.DataFrame, meters_col: str = "avg_distance_m", km_col: str = "avg_distance_km") -> pd.DataFrame:
    """Ensure distance columns exist and are numeric in both meters and km."""
    prepared = df.copy()
    if meters_col in prepared.columns:
        prepared[meters_col] = pd.to_numeric(prepared[meters_col], errors="coerce")
        prepared[km_col] = prepared[meters_col] / 1000
    if km_col not in prepared.columns:
        prepared[km_col] = pd.NA
    prepared[km_col] = pd.to_numeric(prepared[km_col], errors="coerce")
    return prepared


def build_rank_table(
    df: pd.DataFrame, ranking_column: str, ascending: bool, min_rounds: int = 3, limit: int | None = None
) -> pd.DataFrame:
    """Return a filtered and sorted ranking table for the chosen column."""

    if df.empty:
        return pd.DataFrame()
    
    table = df[df["rounds_played"] >= min_rounds].copy()
    table = ensure_distance_columns(table)

    if ranking_column not in table.columns:
        return pd.DataFrame()
    
    table[ranking_column] = pd.to_numeric(table[ranking_column], errors="coerce")
    table["rounds_played"] = pd.to_numeric(table["rounds_played"], errors="coerce")
    table = table[table[ranking_column].notna() & table["rounds_played"].notna()]
    table = table.sort_values(
        by=[ranking_column, "rounds_played"],
        ascending=[ascending, False],
    )
    if limit:
        table = table.head(limit)
    table = table.reset_index(drop=True)
    table["country_name"] = table["country_code"].apply(iso2_to_country_name)

    return table


def highlight_ranking_column(table: pd.DataFrame, ranking_column: str, color: str, display_cols: list[str]):
    """Format and highlight ranking tables."""
    fmt = {
        "correct_country_pct": lambda v: f"{v:.0f}%" if pd.notna(v) else "",
        "avg_score": "{:.0f}",
        "avg_distance_km": "{:.0f}",
        "damage_received_per_round": "{:.0f}"
    }
    if ranking_column in table.columns and ranking_column not in display_cols:
        display_cols = display_cols + [ranking_column]
    styler = table[display_cols].style.format(fmt)
    if ranking_column in table.columns:
        styler = styler.set_properties(subset=[ranking_column], **{"background-color": color})
    return styler


def render_overview_metrics(games_df: pd.DataFrame, rounds_df: pd.DataFrame) -> None:
    """Header KPIs for world map page."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Games", f"{len(games_df)}")
    col2.metric("Rounds", f"{len(rounds_df)}")
    avg_dist = f"{(rounds_df['my_distance_m'].mean() / 1000):.1f}" if "my_distance_m" in rounds_df and pd.notna(rounds_df["my_distance_m"].mean()) else "N/A"
    col3.metric("Avg Distance (km)", avg_dist)
    avg_score = f"{rounds_df['my_score'].mean():.0f}" if "my_score" in rounds_df and pd.notna(rounds_df["my_score"].mean()) else "N/A"
    col4.metric("Avg Score", avg_score)


def render_world_choropleth(map_df: pd.DataFrame, metric: str, metric_label: str) -> None:
    """Render world choropleth centered on ISO3 codes."""
    map_df = map_df.copy()
    map_df = map_df[map_df["country_iso3"].notna() & map_df["country_iso3"].astype(bool)]
    map_df["country_iso3_plot"] = map_df["country_iso3"].str.upper()
    map_df[metric] = pd.to_numeric(map_df[metric], errors="coerce")
    map_df = map_df[map_df[metric].notna()]
    if map_df.empty:
        st.info("No country-level data available for the map.")
        return

    # --- Choropleth de base ---
    fig = px.choropleth(
        map_df,
        locations="country_iso3_plot",
        locationmode="ISO-3",
        hover_name="country_name",
        color=metric,
        hover_data={
            "rounds_played": ":,",
            "correct_rounds": ":,",
            "correct_country_pct": ":.1f",
        },
        color_continuous_scale="Viridis",
    )

    # --- Hover propre ---
    fig.update_traces(
        selector=dict(type="choropleth"),
        marker_line_width=0.4,
        marker_line_color="#ffffff",
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Rounds: %{customdata[0]:,}<br>"
            "Correct: %{customdata[1]:,}<br>"
            "Correct %: %{customdata[2]:.1f}%<extra></extra>"
        ),
        customdata=map_df[["rounds_played", "correct_rounds", "correct_country_pct"]],
    )

    # --- Géométrie : projection rectangulaire type “atlas” ---
    fig.update_geos(
        projection_type="equirectangular",
        fitbounds="locations",
        showcountries=True,
        showcoastlines=False,          # plus de contours de continents
        showland=True,
        landcolor="#f7f7f7",
        showocean=True,
        oceancolor="#e5ecf6",

        lataxis=dict(range=[-60, 85], showgrid=False, dtick=False),
        lonaxis=dict(range=[-180, 180], showgrid=False, dtick=False),
        center=dict(lat=10, lon=0),
    )

    # --- Layout : aucune coupe en bas, carte centrée ---
    fig.update_layout(
        geo=dict(
            domain=dict(x=[0, 0.88], y=[0.05, 0.95]),
        ),
        height=780,
        margin=dict(l=0, r=0, t=10, b=40),
        dragmode="zoom",
        coloraxis_colorbar=dict(title=metric_label),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["pan2d", "pan", "select2d", "lasso2d"],
            "doubleClick": "autosize",
        },
    )





def render_country_focus(summary_df: pd.DataFrame, rounds_df: pd.DataFrame) -> None:
    """Country detail section with latest rounds, mistakes, histogram."""
    st.subheader("Country focus")
    available_countries = summary_df["country_name"].dropna().tolist()
    if not available_countries:
        st.info("No country codes available for focus view.")
        return

    selected_country = st.selectbox("Select a country", available_countries)
    country_metrics = summary_df[summary_df["country_name"] == selected_country].iloc[0]
    correct_display = f"{country_metrics['correct_country_pct']:.1f}%"
    st.markdown(
        f"**{selected_country}** — Avg Score: {country_metrics['avg_score']:.1f} | "
        f"Avg Distance: {country_metrics['avg_distance_km']:.1f} km | "
        f"Correct Country: {correct_display}"
    )

    country_rounds = rounds_df[
        rounds_df["real_country_code"].fillna("").str.lower() == country_metrics["country_code"].lower()
    ]
    if country_rounds.empty:
        st.info("No rounds available for this country.")
        return

    country_rounds_display = country_rounds.copy()
    country_rounds_display["real_country_name"] = country_rounds_display["real_country_code"].apply(iso2_to_country_name)
    country_rounds_display["guessed_country_name"] = country_rounds_display["guessed_country_code"].apply(
        iso2_to_country_name
    )
    if "my_distance_m" in country_rounds_display.columns:
        country_rounds_display["my_distance_km"] = country_rounds_display["my_distance_m"] / 1000
    else:
        country_rounds_display["my_distance_km"] = pd.NA

    last_rounds = (
        country_rounds_display.sort_values("round_start_time", ascending=False)[
            ["game_id", "my_score", "my_distance_km", "real_country_name", "guessed_country_name"]
        ]
        .head(10)
        .rename(columns={"my_distance_km": "distance_km"})
    )
    st.subheader("Latest rounds")
    st.dataframe(last_rounds)

    mistakes_df = country_rounds_display[
        country_rounds_display["guessed_country_code"].fillna("").str.lower() != country_metrics["country_code"].lower()
    ]
    st.subheader("Top mistakes for this country")
    if mistakes_df.empty:
        st.info("No mistakes recorded yet for this country.")
    else:
        mistakes_summary = (
            mistakes_df.assign(guessed_country_code=mistakes_df["guessed_country_code"].fillna(""))
            .groupby("guessed_country_code")
            .size()
            .reset_index(name="mistake_count")
            .sort_values("mistake_count", ascending=False)
        )
        mistakes_summary["guessed_country_name"] = mistakes_summary["guessed_country_code"].apply(iso2_to_country_name)
        mistakes_summary = mistakes_summary[["guessed_country_name", "mistake_count"]]
        st.dataframe(mistakes_summary)

    if "my_distance_m" in country_rounds.columns and country_rounds["my_distance_m"].notna().any():
        country_rounds_hist = country_rounds.copy()
        country_rounds_hist["my_distance_km"] = country_rounds_hist["my_distance_m"] / 1000
        hist = px.histogram(
            country_rounds_hist,
            x="my_distance_km",
            nbins=20,
            title=f"Distance distribution for {country_metrics['country_code']} (km)",
        )
        st.plotly_chart(hist, width="stretch")

def _get_mapbox_token() -> str | None:
    """Return Mapbox token from environment or Streamlit secrets if available."""
    env_token = os.getenv("MAPBOX_TOKEN")
    if env_token:
        return env_token
    try:
        return st.secrets.get("MAPBOX_TOKEN", None) if hasattr(st, "secrets") else None
    except Exception:
        return None


def prepare_datetime_columns(games_df: pd.DataFrame, rounds_df: pd.DataFrame) -> None:
    if "date" in games_df.columns:
        games_df["date"] = pd.to_datetime(games_df["date"], errors="coerce")
    if "round_start_time" in rounds_df.columns:
        rounds_df["round_start_time"] = pd.to_datetime(rounds_df["round_start_time"], errors="coerce")
    if "round_end_time" in rounds_df.columns:
        rounds_df["round_end_time"] = pd.to_datetime(rounds_df["round_end_time"], errors="coerce")


def sidebar_filters(rounds_df: pd.DataFrame) -> Tuple[list[str], list[str], Tuple[pd.Timestamp, pd.Timestamp] | None]:
    st.sidebar.header("Filters")
    if rounds_df.empty:
        st.sidebar.warning("No rounds data available. Please import data first.")
        return [], [], None

    modes = sorted(rounds_df["mode"].dropna().unique().tolist())
    maps = sorted(rounds_df["map_name"].dropna().unique().tolist())

    selected_modes = st.sidebar.multiselect("Modes", options=modes, default=modes)
    selected_maps = st.sidebar.multiselect("Maps", options=maps, default=maps)

    date_range: Tuple[pd.Timestamp, pd.Timestamp] | None = None
    if "round_start_time" in rounds_df.columns and rounds_df["round_start_time"].notna().any():
        round_dates = rounds_df["round_start_time"].dropna().dt.date
        min_date = round_dates.min()
        max_date = round_dates.max()
        selected_date = st.sidebar.date_input("Date range", value=(min_date, max_date))
        if isinstance(selected_date, tuple) and len(selected_date) == 2:
            start, end = selected_date
            if start and end:
                date_range = (pd.to_datetime(start), pd.to_datetime(end))
        elif selected_date:
            start = pd.to_datetime(selected_date)
            date_range = (start, start)

    return selected_modes, selected_maps, date_range


def apply_filters(
    games_df: pd.DataFrame,
    rounds_df: pd.DataFrame,
    modes: Iterable[str],
    maps: Iterable[str],
    date_range: Tuple[pd.Timestamp, pd.Timestamp] | None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    filtered_rounds = rounds_df.copy()

    if not filtered_rounds.empty:
        if modes:
            filtered_rounds = filtered_rounds[filtered_rounds["mode"].isin(modes)]
        if maps:
            filtered_rounds = filtered_rounds[filtered_rounds["map_name"].isin(maps)]
        if date_range and "round_start_time" in filtered_rounds.columns:
            start, end = date_range
            mask = filtered_rounds["round_start_time"].dt.date.between(start.date(), end.date())
            filtered_rounds = filtered_rounds[mask]

    filtered_games = games_df.copy() if filtered_rounds.empty else games_df[games_df["game_id"].isin(filtered_rounds["game_id"].unique())]
    return filtered_games, filtered_rounds


def show_world_map(games_df: pd.DataFrame, rounds_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    st.title("GeoGuessr Performance Map")
    if rounds_df.empty or games_df.empty:
        st.info("No processed duel data available. Please upload a GeoGuessr JSON file on the Import & Data page.")
        return
    render_overview_metrics(games_df, rounds_df)

    if summary_df is None or summary_df.empty:
        st.info("No country-level data available. Adjust filters or import more rounds.")
        return

    summary_df = ensure_distance_columns(summary_df)
    summary_df["country_name"] = summary_df["country_code"].apply(iso2_to_country_name)
    summary_df = summary_df[summary_df["country_name"].astype(bool) & summary_df["country_iso3"].astype(bool)]

    metric_options = {
        "Average score": "avg_score",
        "Average distance (km)": "avg_distance_km",
        "Correct country %": "correct_country_pct",
        "Win rate (round)": "round_win_rate",
    }
    metric_label = st.selectbox("Map metric", list(metric_options.keys()))
    metric_column = metric_options[metric_label]

    st.subheader(f"{metric_label} by Country")
    render_world_choropleth(summary_df, metric_column, metric_label)

    st.subheader("Country focus")
    available_countries = summary_df["country_name"].dropna().tolist()
    if not available_countries:
        st.info("No country codes available for focus view.")
        return

    selected_country = st.selectbox("Select a country", available_countries)
    country_metrics = summary_df[summary_df["country_name"] == selected_country].iloc[0]
    correct_display = f"{country_metrics['correct_country_pct']:.1f}%"
    st.markdown(
        f"**{selected_country}** — Avg Score: {country_metrics['avg_score']:.1f} | "
        f"Avg Distance: {country_metrics['avg_distance_km']:.1f} km | "
        f"Correct Country: {correct_display}"
    )

    country_rounds = rounds_df[
        rounds_df["real_country_code"].fillna("").str.lower() == country_metrics["country_code"].lower()
    ]
    if country_rounds.empty:
        st.info("No rounds available for this country.")
        return

    country_rounds_display = country_rounds.copy()
    country_rounds_display["real_country_name"] = country_rounds_display["real_country_code"].apply(iso2_to_country_name)
    country_rounds_display["guessed_country_name"] = country_rounds_display["guessed_country_code"].apply(
        iso2_to_country_name
    )
    if "my_distance_m" in country_rounds_display.columns:
        country_rounds_display["my_distance_km"] = country_rounds_display["my_distance_m"] / 1000
    else:
        country_rounds_display["my_distance_km"] = pd.NA

    last_rounds = (
        country_rounds_display.sort_values("round_start_time", ascending=False)[
            ["game_id", "my_score", "my_distance_km", "real_country_name", "guessed_country_name"]
        ]
        .head(10)
        .rename(columns={"my_distance_km": "distance_km"})
    )
    st.subheader("Latest rounds")
    st.dataframe(last_rounds)

    mistakes_df = country_rounds_display[
        country_rounds_display["guessed_country_code"].fillna("").str.lower() != country_metrics["country_code"].lower()
    ]
    st.subheader("Top mistakes for this country")
    if mistakes_df.empty:
        st.info("No mistakes recorded yet for this country.")
    else:
        mistakes_summary = (
            mistakes_df.assign(guessed_country_code=mistakes_df["guessed_country_code"].fillna(""))
            .groupby("guessed_country_code")
            .size()
            .reset_index(name="mistake_count")
            .sort_values("mistake_count", ascending=False)
        )
        mistakes_summary["guessed_country_name"] = mistakes_summary["guessed_country_code"].apply(iso2_to_country_name)
        mistakes_summary = mistakes_summary[["guessed_country_name", "mistake_count"]]
        st.dataframe(mistakes_summary)

    if "my_distance_m" in country_rounds.columns and country_rounds["my_distance_m"].notna().any():
        country_rounds_hist = country_rounds.copy()
        country_rounds_hist["my_distance_km"] = country_rounds_hist["my_distance_m"] / 1000
        hist = px.histogram(
            country_rounds_hist,
            x="my_distance_km",
            nbins=20,
            title=f"Distance distribution for {country_metrics['country_code']} (km)",
        )
        st.plotly_chart(hist, width="stretch")


def show_stats_page(games_df: pd.DataFrame, rounds_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    st.title("Country Rankings & Detailed Stats")
    if rounds_df.empty or games_df.empty:
        st.info("No processed duel data available. Please upload a GeoGuessr JSON file on the Import & Data page.")
        return

    guess_time_available = "my_guess_time" in rounds_df.columns and rounds_df["my_guess_time"].notna().any()
    if not guess_time_available:
        st.info("Guess timing metrics will appear after re-importing data generated with the latest pipeline.")

    summary_duels = duels_summary(games_df)
    if not summary_duels.empty:
        metrics = summary_duels.iloc[0]
        cols = st.columns(6)
        cols[0].metric("Total games", f"{int(metrics['total_games'])}")
        cols[1].metric("Wins", f"{int(metrics['wins'])}")
        cols[2].metric("Losses", f"{int(metrics['losses'])}")
        cols[3].metric("Win rate", f"{metrics['win_rate']:.1f}%")
        cols[4].metric("Rated games", f"{int(metrics['rated_games'])}")
        cols[5].metric("Team games", f"{int(metrics['team_games'])}")

    ranking_options = {
        "Average score": ("avg_score", False),
        "Average distance (km)": ("avg_distance_km", True),  # lower is better
        "Correct country %": ("correct_country_pct", False),
        "Total damage received": ("total_damage_received", True), # lower is better
        "Damage received per round": ("damage_received_per_round", True) # lower is better
    }

    ranking_label = st.selectbox("Ranking metric", list(ranking_options.keys()), index=2)
    ranking_column, ascending_for_top = ranking_options[ranking_label]    
    summary_df = ensure_distance_columns(summary_df)
    top_df = build_rank_table(summary_df, ranking_column, ascending_for_top, limit=3)
    bottom_df = build_rank_table(summary_df, ranking_column, not ascending_for_top, limit=3)

    base_cols = ["country_name", "rounds_played", "correct_country_pct", "avg_score", "avg_distance_km", "total_damage_received", "damage_received_per_round"]

    cols = st.columns(2)
    cols[0].subheader(f"Top countries ({ranking_label})")
    if top_df.empty:
        cols[0].info("Not enough rounds to rank countries.")
    else:
        display_cols = [c for c in base_cols if c in top_df.columns]
        if ranking_column in top_df.columns and ranking_column not in display_cols:
            display_cols.append(ranking_column)
        styled_top = highlight_ranking_column(top_df, ranking_column, "#e3f2fd", display_cols)
        cols[0].dataframe(styled_top, use_container_width=True)

    cols[1].subheader(f"Bottom countries ({ranking_label})")
    if bottom_df.empty:
        cols[1].info("Not enough rounds to rank countries.")
    else:
        display_cols = [c for c in base_cols if c in bottom_df.columns]
        styled_bottom = highlight_ranking_column(bottom_df, ranking_column, "#fdecea", display_cols)
        cols[1].dataframe(styled_bottom, use_container_width=True)

    summary_df_display = summary_df.copy()
    summary_df_display["country_name"] = summary_df_display["country_code"].apply(iso2_to_country_name)

    
    if "avg_distance_m" in summary_df_display.columns:
        summary_df_display["avg_distance_km"] = summary_df_display["avg_distance_m"] / 1000
    else:
        summary_df_display["avg_distance_km"] = pd.NA

    display_columns = [
        "country_name",
        "games_played",
        "rounds_played",
        "correct_rounds",
        "correct_country_pct",
        "round_win_rate",
        "avg_score",
        "avg_distance_km",
        "avg_guess_time",
        "total_damage_dealt",
        "total_damage_received",
        "damage_dealt_per_round",
        "damage_received_per_round",
    ]

    summary_df_display = summary_df_display[[col for col in display_columns if col in summary_df_display.columns]]
    st.subheader("Full country summary")
    st.dataframe(format_summary_table(summary_df_display), use_container_width=True)


    confusion_df = country_confusion(rounds_df)
    st.subheader("Country confusion (true vs guessed)")
    if confusion_df.empty:
        st.info("No guessed_country_code data yet.")
    else:
        confusion_display = confusion_df.copy()
        confusion_display["real_country_name"] = confusion_display["real_country_code"].apply(iso2_to_country_name)
        confusion_display["guessed_country_name"] = confusion_display["guessed_country_code"].apply(
            iso2_to_country_name
        )
        st.dataframe(
            confusion_display[
                ["real_country_name", "guessed_country_name", "count"]
            ]
            .sort_values("count", ascending=False)
            .head(20)
        )

    ts_df = score_timeseries(rounds_df)
    if not ts_df.empty:
        st.subheader("Time series performance")
        ts_reset = ts_df.reset_index().rename(columns={"round_date": "date"})
        distance_col = None
        if "avg_distance_per_day" in ts_reset.columns:
            ts_reset["avg_distance_km_per_day"] = ts_reset["avg_distance_per_day"] / 1000
            distance_col = "avg_distance_km_per_day"
        line_score = px.line(ts_reset, x="date", y="avg_score_per_day", title="Average score per day")
        line_distance = (
            px.line(
                ts_reset,
                x="date",
                y=distance_col,
                title="Average distance per day (km)",
            )
            if distance_col
            else None
        )
        bar_rounds = px.bar(ts_reset, x="date", y="rounds_played_per_day", title="Rounds played per day")
        st.plotly_chart(line_score, width="stretch")
        if line_distance is not None:
            st.plotly_chart(line_distance, width="stretch")
        st.plotly_chart(bar_rounds, width="stretch")

    detail_df = detailed_round_stats(rounds_df)
    if not detail_df.empty:
        st.subheader("Round-level descriptive statistics")
        detail_display = detail_df.copy()
        if "my_distance_m" in detail_display.index:
            detail_display.loc["my_distance_m"] = detail_display.loc["my_distance_m"] / 1000
            detail_display = detail_display.rename(index={"my_distance_m": "my_distance_km"})
        st.dataframe(detail_display)


def show_import_page(games_df: pd.DataFrame, rounds_df: pd.DataFrame) -> None:
    st.title("Import GeoGuessr JSON")
    st.write(
        "Upload your GeoGuessr Tweaks duel exports here to refresh the analytics dashboard. "
        "Processed data is stored locally in `data_processed/`."
    )
    st.caption("Tip: the player ID is detected automatically. Upload at least 5 games so we can find your profile.")

    if games_df.empty and rounds_df.empty:
        st.warning("No processed data available yet.")
    else:
        total_games = len(games_df)
        total_rounds = len(rounds_df)
        st.info(
            f"Current dataset: **{total_games} games** and **{total_rounds} rounds** "
            "loaded from processed CSV files."
        )
        if "date" in games_df.columns and games_df["date"].notna().any():
            min_date = games_df["date"].min()
            max_date = games_df["date"].max()
            st.write(f"Game dates: {min_date.date()} → {max_date.date()}")
        elif "round_start_time" in rounds_df.columns and rounds_df["round_start_time"].notna().any():
            min_date = rounds_df["round_start_time"].min()
            max_date = rounds_df["round_start_time"].max()
            st.write(f"Round dates: {min_date.date()} → {max_date.date()}")

    uploaded_file = st.file_uploader("Upload GeoGuessr Tweaks JSON file", type=["json"])
    if uploaded_file:
        try:
            raw_json = json.loads(uploaded_file.getvalue().decode("utf-8"))
            with st.spinner("Processing uploaded JSON..."):
                process_raw_data(raw_json)
        except json.JSONDecodeError:
            st.error("Uploaded file is not valid JSON.")

    st.divider()
    raw_path = st.text_input("Process JSON from disk", value="data_raw/data_games.json")
    if st.button("Process file"):
        try:
            raw_json = load_raw_json(raw_path)
            with st.spinner("Processing JSON file..."):
                process_raw_data(raw_json)
        except FileNotFoundError:
            st.error("Specified file was not found.")
        except json.JSONDecodeError:
            st.error("Failed to parse JSON file.")

    st.caption("You may need to refresh the app after importing to see updated data.")


def process_raw_data(raw_json) -> None:
    games_raw = normalize_games(raw_json)
    if not games_raw:
        st.warning("Uploaded file did not contain valid games.")
        return

    games_path = Path("data_processed/games.csv")
    rounds_path = Path("data_processed/rounds.csv")
    existing_games = pd.read_csv(games_path) if games_path.exists() else pd.DataFrame()
    existing_rounds = pd.read_csv(rounds_path) if rounds_path.exists() else pd.DataFrame()
    existing_ids = set(existing_games["game_id"].unique()) if not existing_games.empty else set()

    new_games_raw = [g for g in games_raw if g.get("gameId") not in existing_ids]
    if not new_games_raw:
        st.info("No new games detected in the uploaded JSON.")
        return

    try:
        new_games = build_games_dataframe(new_games_raw)
        new_rounds = build_rounds_dataframe(new_games_raw)
    except ValueError as exc:
        st.error(str(exc))
        return

    games_df = pd.concat([existing_games, new_games], ignore_index=True) if not new_games.empty else existing_games
    rounds_df = pd.concat([existing_rounds, new_rounds], ignore_index=True) if not new_rounds.empty else existing_rounds

    if not games_df.empty:
        games_df = games_df.drop_duplicates(subset=["game_id"], keep="last")
    if not rounds_df.empty:
        rounds_df = rounds_df.drop_duplicates(subset=["game_id", "round_number"], keep="last")

    save_dataframes(games_df, rounds_df, "data_processed")
    try:
        load_data_cached.clear()
    except Exception:
        pass
    try:
        compute_summary.clear()
    except Exception:
        pass
    st.success(
        f"Data successfully imported. CSV files now contain {len(games_df)} games and {len(rounds_df)} rounds."
    )
    st.info("Refresh the app to load the newly generated CSV files on other pages.")


def main() -> None:
    st.set_page_config(page_title="GeoGuessr Analytics", layout="wide")

    games_df, rounds_df = load_data()
    prepare_datetime_columns(games_df, rounds_df)

    page = st.sidebar.radio("Navigation", ["World Map", "Stats & Rankings", "Import & Data"])

    if games_df.empty or rounds_df.empty:
        st.warning("No data processed yet, please use 'Import & Data' page to upload JSON exports.")

    selected_modes, selected_maps, selected_date_range = sidebar_filters(rounds_df)
    filtered_games, filtered_rounds = apply_filters(
        games_df, rounds_df, selected_modes, selected_maps, selected_date_range
    )

    summary_df = compute_summary(filtered_rounds)

    if page == "World Map":
        show_world_map(filtered_games, filtered_rounds, summary_df)
    elif page == "Stats & Rankings":
        show_stats_page(filtered_games, filtered_rounds, summary_df)
    else:
        show_import_page(games_df, rounds_df)


if __name__ == "__main__":
    main()
