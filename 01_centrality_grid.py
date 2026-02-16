# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 14:56:09 2026

@author: kbonsu
"""

# scripts/03_centrality_grid.py

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path.cwd().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUT = ROOT / "outputs" / "tables"

PROCESSED.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:2154"

GRID_GPKG   = PROCESSED / "grid_polarity_employment.gpkg"   # grid with population
SIRENE_CSV  = PROCESSED / "BPE24_idf.csv"               # establishments

OUTPUT_GPKG = PROCESSED / "grid_centrality_index.gpkg"
OUTPUT_CSV  = OUTPUT / "grid_centrality_index.csv"

# Parameters
WALK_RADIUS_M = 800   # walking catchment
POP_COL = "population"       # population column in grid

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

grid = gpd.read_file(GRID_GPKG).to_crs(CRS)

bpe_df = pd.read_csv(SIRENE_CSV)
bpe = gpd.GeoDataFrame(
    bpe_df,
    geometry=gpd.points_from_xy(
        bpe_df["LAMBERT_X"],
        bpe_df["LAMBERT_Y"]
    ),
    crs="EPSG:2154"
)

# --------------------------------------------------
# PREP GRID
# --------------------------------------------------

grid["population"] = grid[POP_COL].fillna(0).astype(float)

# Grid centroids for distance-based logic
grid_centroids = grid.copy()
grid_centroids["geometry"] = grid_centroids.geometry.centroid

# --------------------------------------------------
# ESTABLISHMENTS WITHIN WALK DISTANCE
# --------------------------------------------------

# Buffer grid centroids (faster than buffering SIRENE)
grid_buffers = grid_centroids.copy()
grid_buffers["geometry"] = grid_buffers.geometry.buffer(WALK_RADIUS_M)

# Spatial join: establishments reachable from each grid cell
grid_bpe = gpd.sjoin(
    grid_buffers[["geometry"]],
    bpe[["geometry"]],
    how="left",
    predicate="contains"
)

# Count establishments per grid cell
estab_counts = (
    grid_bpe
    .groupby(grid_bpe.index)
    .size()
    .rename("estab_accessible")
)

grid["estab_accessible"] = estab_counts
grid["estab_accessible"] = grid["estab_accessible"].fillna(0)

# --------------------------------------------------
# GRID CENTRALITY METRICS
# --------------------------------------------------

# ---- 1. Activity intensity (log-scaled)
grid["activity_score"] = 100 * (
    np.log1p(grid["estab_accessible"]) /
    np.log1p(grid["estab_accessible"].max())
)

# ---- 2. Walkable activity presence (binary / smooth)
# Saturates quickly: 1–2 establishments already signal centrality
grid["walk_score"] = 100 * (
    1 - np.exp(-grid["estab_accessible"] / 3)
)

# ---- 3. Population density (per hectare, log-scaled)
grid["area_m2"] = grid.geometry.area
grid["pop_density_ha"] = (
    grid["population"] / (grid["area_m2"] / 10_000)
).replace([np.inf, np.nan], 0)

grid["density_score"] = 100 * (
    np.log1p(grid["pop_density_ha"]) /
    np.log1p(grid["pop_density_ha"].max())
)

# --------------------------------------------------
# GRID CENTRALITY INDEX (GCI)
# --------------------------------------------------

grid["GCI"] = (
    0.40 * grid["activity_score"] +
    0.35 * grid["walk_score"] +
    0.25 * grid["density_score"]
)

# Mask empty cells
grid.loc[
    (grid["population"] == 0) & (grid["estab_accessible"] == 0),
    ["activity_score", "walk_score", "density_score", "GCI"]
] = 0

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

grid.to_file(OUTPUT_GPKG, driver="GPKG")

grid.drop(columns="geometry").to_csv(
    OUTPUT_CSV,
    index=False
)

print("✅ Grid-based centrality index computed and saved (CSV + GPKG)")
