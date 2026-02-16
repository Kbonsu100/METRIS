# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 11:35:19 2026

@author: kbonsu
"""

# scripts/02_employment_grid.py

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

# Grid-level employment input
# Must contain: grid_id, total_jobs, active_population, naf_diversity, geometry
GRID_JOBS = PROCESSED / "grid_polarity_employment.gpkg"

# Outputs
OUTPUT_GPKG = PROCESSED / "grid_employment_index.gpkg"
OUTPUT_CSV  = OUTPUT / "grid_employment_index.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

grid = gpd.read_file(GRID_JOBS)

# Ensure numeric
for col in ["total_jobs", "active_population", "naf_diversity"]:
    grid[col] = grid[col].fillna(0).astype(float)

# --------------------------------------------------
# GRID EMPLOYMENT METRICS
# --------------------------------------------------

# ---- 1. Job density (log-scaled, saturating)
# Avoid domination by large job clusters
grid["jobs_score"] = 100 * (
    np.log1p(grid["total_jobs"]) /
    np.log1p(grid["total_jobs"].max())
)

# ---- 2. Job–resident balance
# Ratio centered on employment function
grid["job_res_ratio"] = (
    grid["total_jobs"] /
    grid["active_population"].replace({0: np.nan})
).fillna(0)

# Cap extreme values (pure job zones)
JRR_CAP = 3
grid["job_res_ratio_capped"] = grid["job_res_ratio"].clip(upper=JRR_CAP)

grid["jrr_score"] = 100 * (
    grid["job_res_ratio_capped"] / JRR_CAP
)

# ---- 3. Economic diversity (assumed already normalized-ish)
# If naf_diversity is entropy-like, linear scaling is fine
grid["naf_score"] = 100 * (
    grid["naf_diversity"] /
    grid["naf_diversity"].max()
)

# --------------------------------------------------
# GRID EMPLOYMENT INDEX (GEI)
# --------------------------------------------------

grid["GEI"] = (
    0.45 * grid["jobs_score"] +
    0.35 * grid["jrr_score"] +
    0.20 * grid["naf_score"]
)

# Optional: mask empty cells
grid.loc[grid["total_jobs"] == 0, ["GEI", "jobs_score", "jrr_score", "naf_score"]] = 0

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

grid.to_file(OUTPUT_GPKG, driver="GPKG")

grid.drop(columns="geometry").to_csv(
    OUTPUT_CSV,
    index=False
)

print("✅ Grid-based employment index computed and saved (CSV + GPKG)")
