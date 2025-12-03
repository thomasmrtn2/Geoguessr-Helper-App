"""Geographic helper utilities for GeoGuessr analytics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import geopandas as gpd
import pandas as pd
import pycountry
from shapely.geometry import Point

GEOB_PATH = Path("data_raw/geoboundaries/adm0.geojson")
FALLBACK_ISO2 = "-99"

_WORLD_WGS84: gpd.GeoDataFrame | None = None
_SINDEX = None
_WORLD_GEOJSON: dict | None = None


def load_world_geoboundaries() -> tuple[gpd.GeoDataFrame, any]:
    """Load geoBoundaries ADM0 dataset and cache world/sindex."""
    global _WORLD_WGS84, _SINDEX, _WORLD_GEOJSON
    if _WORLD_WGS84 is not None and _SINDEX is not None:
        return _WORLD_WGS84, _SINDEX

    world = gpd.read_file(GEOB_PATH)
    if world.crs is None:
        world.set_crs("EPSG:4326", inplace=True)
    else:
        world = world.to_crs("EPSG:4326")

    if "shapeGroup" not in world.columns:
        raise ValueError("shapeGroup column missing from geoBoundaries dataset.")

    def iso3_to_iso2(iso3: str) -> str:
        code = str(iso3).strip().upper()
        if not code:
            return FALLBACK_ISO2
        try:
            country = pycountry.countries.get(alpha_3=code)
            return country.alpha_2.lower() if country else FALLBACK_ISO2
        except LookupError:
            return FALLBACK_ISO2

    world = world.assign(iso2=world["shapeGroup"].apply(iso3_to_iso2))
    world = world[world["iso2"].notna()]
    _WORLD_WGS84 = world[["iso2", "geometry"]].copy()
    _SINDEX = _WORLD_WGS84.sindex
    _WORLD_GEOJSON = json.loads(_WORLD_WGS84.to_json())
    return _WORLD_WGS84, _SINDEX


def get_world_geojson() -> dict:
    """Return the geoBoundaries ADM0 GeoJSON."""
    if _WORLD_GEOJSON is None:
        load_world_geoboundaries()
    return _WORLD_GEOJSON  # type: ignore[return-value]


def detect_country_from_latlon(lat: float | None, lon: float | None) -> str:
    """Return ISO2 lowercase country code for a given lat/lon."""
    if lat is None or lon is None:
        return FALLBACK_ISO2

    world, sindex = load_world_geoboundaries()
    point = Point(float(lon), float(lat))
    # First try strict containment
    candidate_idx = list(sindex.query(point, predicate="contains"))
    if not candidate_idx:
        # Some points may fall on borders; try intersects
        candidate_idx = list(sindex.query(point, predicate="intersects"))
    if candidate_idx:
        idx = candidate_idx[0]
        iso_code = world.iloc[idx]["iso2"]
        return iso_code if isinstance(iso_code, str) else FALLBACK_ISO2

    # Fallback: nearest within 5km
    world_metric = load_world_geoboundaries()[0].to_crs("EPSG:3857")
    point_metric = gpd.GeoSeries([point], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
    distances = world_metric.distance(point_metric)
    nearest_idx = distances.idxmin()
    nearest_distance = distances.loc[nearest_idx]
    if pd.notna(nearest_distance) and nearest_distance <= 5000:
        iso_code = world.iloc[nearest_idx]["iso2"]
        return iso_code if isinstance(iso_code, str) else FALLBACK_ISO2

    return FALLBACK_ISO2


def add_country_code_from_latlon(
    df: pd.DataFrame, lat_col: str, lon_col: str, target_col: str = "guessed_country_code"
) -> pd.DataFrame:
    """Assign ISO2 lowercase country codes for guess coordinates using geoBoundaries."""
    result = df.copy()
    if lat_col not in result.columns or lon_col not in result.columns:
        return result

    result[lat_col] = pd.to_numeric(result[lat_col], errors="coerce")
    result[lon_col] = pd.to_numeric(result[lon_col], errors="coerce")
    result[target_col] = FALLBACK_ISO2

    valid_mask = result[lat_col].notna() & result[lon_col].notna()
    if valid_mask.any():
        result.loc[valid_mask, target_col] = result.loc[valid_mask].apply(
            lambda row: detect_country_from_latlon(row[lat_col], row[lon_col]),
            axis=1,
        )
    result[target_col] = result[target_col].astype("string")
    return result


def has_world_geometries() -> bool:
    """Return True when geoBoundaries ADM0 geometries are available."""
    try:
        load_world_geoboundaries()
        return True
    except (OSError, FileNotFoundError, ValueError):
        return False
