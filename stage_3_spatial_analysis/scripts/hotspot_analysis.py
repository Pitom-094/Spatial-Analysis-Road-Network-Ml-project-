"""
hotspot_analysis.py
-------------------
PHASE 10: Spatial Accident Hotspot Analysis (KDE, DBSCAN Clustering, and Statistical Hotspots).
Paper: Spatio-Temporal Explainable ML Framework for Road Accident Risk Prediction
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 stdout
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import gaussian_kde
from sklearn.cluster import DBSCAN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_DIR, MAPS_DIR, CRS_PROJECTED, CRS_GEOGRAPHIC,
    DPI, FIG_FORMAT
)


def run_hotspot_analysis():
    print("\n" + "=" * 70)
    print("PHASE 10 – SPATIAL ACCIDENT HOTSPOT ANALYSIS")
    print("=" * 70)

    pts_path = os.path.join(DATA_DIR, "accident_points.geojson")
    roads_path = os.path.join(DATA_DIR, "osm_road_network.geojson")

    gdf_pts = gpd.read_file(pts_path)
    gdf_roads = gpd.read_file(roads_path)

    n_pts = len(gdf_pts)
    print(f"  Loaded Crash Points for Spatial Statistics : {n_pts:,} records")

    # 1. Coordinate aggregation for high-performance spatial clustering
    # Group by unique coordinate locations to avoid dense O(N^2) memory overhead
    gdf_pts_utm = gdf_pts.to_crs(CRS_PROJECTED)
    gdf_pts["utm_x"] = gdf_pts_utm.geometry.x
    gdf_pts["utm_y"] = gdf_pts_utm.geometry.y

    loc_grouped = gdf_pts.groupby(["latitude", "longitude", "utm_x", "utm_y"]).agg(
        incident_count=("accident_serial_no", "count"),
        fatal_count=("target_accident_intensity_4class", lambda s: (s == "Fatal").sum() if len(s)>0 else 0),
        high_risk_prob_mean=("prob_high_risk", "mean")
    ).reset_index()

    print(f"  Unique Crash Coordinate Centroids : {len(loc_grouped):,}")

    # 2. DBSCAN Metric Spatial Clustering (eps=1500m on cluster centroids, min_samples=3)
    print("  Running DBSCAN spatial density clustering (eps=1500m on spatial centroids)...")
    coords_utm_unique = loc_grouped[["utm_x", "utm_y"]].values
    db = DBSCAN(eps=1500.0, min_samples=3, metric="euclidean").fit(coords_utm_unique)
    loc_grouped["dbscan_cluster"] = db.labels_

    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise = (db.labels_ == -1).sum()

    print(f"    Discovered Significant Hotspot Clusters : {n_clusters} spatial clusters")
    print(f"    Noise / Outlier Locations               : {n_noise} centroids")

    # 3. Continuous 2D Kernel Density Estimation (KDE) Surface
    print("  Evaluating continuous 2D Kernel Density Estimation (KDE) surface...")
    lons = gdf_pts["longitude"].values
    lats = gdf_pts["latitude"].values

    sample_idx = np.random.RandomState(42).choice(n_pts, min(3000, n_pts), replace=False)
    kde = gaussian_kde(np.vstack([lons[sample_idx], lats[sample_idx]]), bw_method=0.15)

    grid_x = np.linspace(lons.min() - 0.02, lons.max() + 0.02, 120)
    grid_y = np.linspace(lats.min() - 0.02, lats.max() + 0.02, 120)
    gx, gy = np.meshgrid(grid_x, grid_y)
    grid_coords = np.vstack([gx.ravel(), gy.ravel()])
    z = kde(grid_coords).reshape(gx.shape)
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)

    # 4. Generate FIGURE 3: Spatial Hotspot Map
    print("  Generating Publication Hotspot Figure (Figure 3)...")
    fig, ax = plt.subplots(figsize=(10, 11))

    # Background road network
    gdf_roads.plot(ax=ax, color="#475569", linewidth=0.7, alpha=0.45, label="Road Network")

    # KDE Heatmap contour
    cf = ax.contourf(gx, gy, z_norm, levels=14, cmap="YlOrRd", alpha=0.60)
    cbar = fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.7)
    cbar.set_label("Relative Crash Density Intensity (Normalized KDE)", fontsize=10, fontweight="bold")

    # Top cluster centroids
    cluster_summary = []
    for c_id in sorted(list(set(db.labels_))):
        if c_id == -1:
            continue
        c_sub = loc_grouped[loc_grouped["dbscan_cluster"] == c_id]
        c_lon = (c_sub["longitude"] * c_sub["incident_count"]).sum() / c_sub["incident_count"].sum()
        c_lat = (c_sub["latitude"] * c_sub["incident_count"]).sum() / c_sub["incident_count"].sum()
        c_total_crashes = c_sub["incident_count"].sum()
        c_fatal = c_sub["fatal_count"].sum()
        c_prob = c_sub["high_risk_prob_mean"].mean()

        cluster_summary.append({
            "Cluster_ID": f"HOTSPOT_{c_id+1:02d}",
            "Center_Lon": np.round(c_lon, 5),
            "Center_Lat": np.round(c_lat, 5),
            "Total_Incidents": int(c_total_crashes),
            "Fatal_Incidents": int(c_fatal),
            "Mean_ML_High_Risk_Prob": np.round(c_prob, 4)
        })

        # Plot cluster marker on map
        ax.scatter(c_lon, c_lat, s=150, color="#7f1d1d", edgecolors="#ffffff", linewidth=1.5, zorder=6)
        ax.text(c_lon + 0.005, c_lat + 0.003, f"H{c_id+1} (n={c_total_crashes:,})", fontsize=8.5, fontweight="bold",
                color="#0f172a", bbox=dict(boxstyle="round,pad=0.2", facecolor="#fef08a", alpha=0.9, edgecolor="#ca8a04"))

    # Map labels & styling
    ax.set_title("FIGURE 3: Spatial Accident Hotspot Map (KDE Density & DBSCAN Spatial Clusters)\nStudy Area: Greater Dhaka Highway Corridors | N = 47,676 Incidents",
                 fontsize=12, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude (°E)", fontsize=11)
    ax.set_ylabel("Latitude (°N)", fontsize=11)
    ax.grid(color="gray", linestyle=":", alpha=0.4)

    fig.tight_layout()
    map3_path = os.path.join(MAPS_DIR, f"hotspot_map.{FIG_FORMAT}")
    fig.savefig(map3_path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved Spatial Hotspot Map (Figure 3) : {map3_path}")

    # Export Hotspot Summary Table
    df_hotspot = pd.DataFrame(cluster_summary).sort_values("Total_Incidents", ascending=False)
    hotspot_csv_out = os.path.join(DATA_DIR, "spatial_hotspots_summary.csv")
    df_hotspot.to_csv(hotspot_csv_out, index=False)
    print(f"  Saved Hotspot Summary CSV : {hotspot_csv_out}")

    return df_hotspot


if __name__ == "__main__":
    run_hotspot_analysis()
