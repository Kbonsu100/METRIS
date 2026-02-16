# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 10:14:10 2026

@author: kbonsu
"""

import geopandas as gpd
import pandas as pd
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ISOCHRONES = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/upload/accessibility/isochrones_walk_only.gpkg"
POP_GRID   = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/processed/grid_polarity_employment.gpkg"

GTFS_STOPS      = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/raw/gtfs/stops.txt"
GTFS_STOP_TIMES = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/raw/gtfs/stop_times.txt"
GTFS_TRIPS      = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/raw/gtfs/trips.txt"
GTFS_ROUTES     = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/raw/gtfs/routes.txt"

OUTPUT_GPKG = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/preprocess/grid_accessibility.gpkg"
OUTPUT_CSV  = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/preprocess/grid_accessibility.csv"

CRS = "EPSG:2154"
THRESHOLD_SEC = 600  # 10 minutes walk

# --------------------------------------------------
# LOAD ISOCHRONES
# --------------------------------------------------

iso = gpd.read_file(ISOCHRONES)
if iso.crs is None:
    iso = iso.set_crs("EPSG:4326")

iso = iso.to_crs(CRS)
iso["time"] = iso["time"].astype(int)
iso = iso[iso["time"] == THRESHOLD_SEC].copy()
iso = iso.reset_index(drop=True)
iso["iso_id"] = iso.index

# --------------------------------------------------
# LOAD GRID
# --------------------------------------------------

grid = gpd.read_file(POP_GRID).to_crs(CRS)

# --------------------------------------------------
# LOAD GTFS
# --------------------------------------------------

stops = pd.read_csv(GTFS_STOPS)
stops = gpd.GeoDataFrame(
    stops,
    geometry=gpd.points_from_xy(stops.stop_lon, stops.stop_lat),
    crs="EPSG:4326"
).to_crs(CRS)

stop_times = pd.read_csv(GTFS_STOP_TIMES, low_memory=False)
trips = pd.read_csv(GTFS_TRIPS, low_memory=False)
routes = pd.read_csv(GTFS_ROUTES, low_memory=False)

# --------------------------------------------------
# GTFS HELPERS
# --------------------------------------------------

def to_sec(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s

stop_times["dep_sec"] = stop_times["departure_time"].apply(to_sec)

# --------------------------------------------------
# PEAK HOUR SERVICE (07–09)
# --------------------------------------------------

peak = stop_times[
    (stop_times["dep_sec"] >= 7 * 3600) &
    (stop_times["dep_sec"] < 9 * 3600)
]

freq_by_stop = peak.groupby("stop_id").size().rename("peak_departures")

stops = stops.merge(freq_by_stop, on="stop_id", how="left")
stops["peak_departures"] = stops["peak_departures"].fillna(0)

trip_routes = trips.merge(routes, on="route_id")

stop_modes = (
    stop_times[["stop_id", "trip_id"]]
    .merge(trip_routes[["trip_id", "route_type"]], on="trip_id")
    .drop_duplicates()
)

stops = stops.merge(stop_modes, on="stop_id", how="left")

# --------------------------------------------------
# GRID → ISOCHRONE
# --------------------------------------------------

grid = gpd.sjoin(
    grid,
    iso[["iso_id", "geometry"]],
    how="left",
    predicate="within"
)

grid = grid.drop(columns=[c for c in grid.columns if c.startswith("index_")])
grid["has_access"] = (~grid["iso_id"].isna()).astype(int)

# --------------------------------------------------
# ISOCHRONE → STOPS
# --------------------------------------------------

iso_stops = gpd.sjoin(
    iso,
    stops[["stop_id", "peak_departures", "route_type", "geometry"]],
    how="left",
    predicate="intersects"
)

iso_metrics = (
    iso_stops
    .groupby("iso_id")
    .agg(
        avg_accessible_stops=("stop_id", "nunique"),
        avg_peak_departures=("peak_departures", "sum"),
        bus=("route_type", lambda x: int((x == 3).any())),
        tram=("route_type", lambda x: int((x == 0).any())),
        metro=("route_type", lambda x: int((x == 1).any())),
        train=("route_type", lambda x: int((x == 2).any())),
    )
    .reset_index()
)

grid = grid.merge(iso_metrics, on="iso_id", how="left").fillna(0)

# --------------------------------------------------
# GRID ACCESSIBILITY INDEX (GAI)
# --------------------------------------------------

# ---- 1. Walkable supply (saturating)
grid["supply_score"] = 100 * (
    1 - np.exp(-grid["avg_accessible_stops"] / 5)
)

# ---- 2. Service intensity (log-scaled)
grid["freq_score"] = 100 * (
    np.log1p(grid["avg_peak_departures"]) /
    np.log1p(grid["avg_peak_departures"].max())
)

# ---- 3. Mode hierarchy
grid["mode_score"] = 100 * (
    0.45 * grid["train"] +
    0.35 * grid["metro"] +
    0.15 * grid["tram"] +
    0.05 * grid["bus"]
)

# ---- Final index
grid["GAI"] = (
    0.40 * grid["supply_score"] +
    0.35 * grid["freq_score"] +
    0.25 * grid["mode_score"]
)

# Ensure unreachable cells are zero
grid.loc[grid["has_access"] == 0, [
    "supply_score", "freq_score", "mode_score", "GAI"
]] = 0

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

grid.to_file(OUTPUT_GPKG, driver="GPKG")
grid.drop(columns="geometry").to_csv(OUTPUT_CSV, index=False)

print("✅ Grid-based accessibility index computed and saved (CSV + GPKG)")
