# -*- coding: utf-8 -*-
"""
Created on Mon Feb  2 15:09:17 2026

@author: kbonsu
"""

import geopandas as gpd
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Path to your GeoPackage
gpkg_path = "C:/Users/kbonsu/Desktop/IDF Project/sdrif-baseline/data/preprocess/polarities_results_polygons.gpkg"


gdf = gpd.read_file(gpkg_path)

# Select the functional indicators
features = [
    "GEI",
    "GCI",
    "GAI"
]

X = gdf[features].copy()

print(X.describe())

# Standardize indicators
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA: dimensional structure
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)


# Explained variance
pca_variance = pd.DataFrame({
    "Component": ["PC1", "PC2", "PC3"],
    "Explained_Variance": pca.explained_variance_ratio_,
    "Cumulative": np.cumsum(pca.explained_variance_ratio_)
})

print(pca_variance)

# Loadings (critical for interpretation)
pca_loadings = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=["PC1", "PC2", "PC3"]
)

print(pca_loadings)


# Attach PCA scores to the GeoDataFrame
gdf["PC1"] = X_pca[:, 0]
gdf["PC2"] = X_pca[:, 1]
gdf["PC3"] = X_pca[:, 2]


# Choose number of clusters (silhouette test)
silhouette_scores = {}

for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = kmeans.fit_predict(gdf[["PC1", "PC2"]])
    score = silhouette_score(gdf[["PC1", "PC2"]], labels)
    silhouette_scores[k] = round(score, 3)

print(silhouette_scores)

# Clustering
k = 4  # or 5
kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)

gdf["cluster_ml"] = kmeans.fit_predict(gdf[["PC1", "PC2"]])

# Cluster Profile
cluster_profiles = (
    gdf.groupby("cluster_ml")[features + ["PC1", "PC2"]]
       .mean()
       .round(2)
)

print(cluster_profiles)

# compare with rule based typology
comparison = pd.crosstab(
    gdf["cluster_ml"],
    gdf["polarity_type"],
    normalize="index"
).round(2)

print(comparison)


# Save results back to a GeoPackage
out_path = "/mnt/data/polarities_results_pca_cluster.gpkg"

gdf.to_file(
    out_path,
    layer="polarities_pca_cluster",
    driver="GPKG"
)


