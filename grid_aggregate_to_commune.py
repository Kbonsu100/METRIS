# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 16:44:27 2026

@author: kbonsu
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path.cwd().parent
PROCESSED = ROOT / "data" / "processed"

CRS = "EPSG:2154"

GRID_CPI_GPKG = PROCESSED / "grid_composite_polarity_index.gpkg"
COMMUNES_GPKG = PROCESSED / "communes_polarities.gpkg"

OUTPUT_GPKG = PROCESSED / "grid_commune_polarity_indices.gpkg"
OUTPUT_CSV  = PROCESSED / "grid_commune_polarity_indices.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

grid = gpd.read_file(GRID_CPI_GPKG)
communes = gpd.read_file(COMMUNES_GPKG).to_crs(CRS)

# Safety
grid["population"] = grid["population"].fillna(0)
grid["insee_com"] = grid["insee_com"].astype(str)
communes["insee_com"] = communes["insee_com"].astype(str)

# --------------------------------------------------
# POPULATION-WEIGHTED AGGREGATION
# --------------------------------------------------

def weighted_mean(df, value, weight):
    w = df[weight]
    v = df[value]
    if w.sum() == 0:
        return 0
    return (v * w).sum() / w.sum()

agg = (
    grid
    .groupby("insee_com")
    .apply(lambda df: pd.Series({
        "GAI": weighted_mean(df, "GAI", "population"),
        "GEI": weighted_mean(df, "GEI", "population"),
        "GCI": weighted_mean(df, "GCI", "population"),
        "CPI": weighted_mean(df, "CPI", "population"),
        "total_population": df["population"].sum()
    }))
    .reset_index()
)

# --------------------------------------------------
# JOIN TO COMMUNE GEOMETRY
# --------------------------------------------------

commune_pol = communes.merge(
    agg,
    on="insee_com",
    how="left"
)

# Fill non-urban communes
for col in ["GAI", "GEI", "GCI", "CPI"]:
    commune_pol[col] = commune_pol[col].fillna(0)

# --------------------------------------------------
# SAVE
# --------------------------------------------------

commune_pol.to_file(OUTPUT_GPKG, driver="GPKG")
commune_pol.drop(columns="geometry").to_csv(OUTPUT_CSV, index=False)

print("✅ All indices aggregated to insee_com (population-weighted).")
