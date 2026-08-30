"""
road_aggregation.py
-------------------
PHASE 11, 12, 13 & 14: Road-Level Accident Aggregation, Spatio-Temporal Panel Dataset,
and Strict Temporal/Spatial Leakage Prevention.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_DIR, REPORTS_DIR
)


def run_road_aggregation_and_spatiotemporal():
    print("\n" + "=" * 70)
    print("PHASE 11, 12, 13 & 14 – ROAD AGGREGATION & SPATIO-TEMPORAL PANEL CONSTRUCTION")
    print("=" * 70)

    roads_path = os.path.join(DATA_DIR, "osm_road_network.geojson")
    map_csv_path = os.path.join(DATA_DIR, "accident_road_mapping.csv")

    gdf_roads = gpd.read_file(roads_path)
    df_map = pd.read_csv(map_csv_path)

    print(f"  Loaded Road Network Segments : {len(gdf_roads):,}")
    print(f"  Loaded Matched Crash Records : {len(df_map):,}")

    # 1. Road-Level Spatial Aggregation (Static Dataset)
    print("\n  ─── Phase 11: Constructing Static Road-Level Accident Dataset ───")
    
    # Accurate severity detection
    df_map["is_fatal"] = (
        (df_map["Severity_3Class"] == "Fatal") |
        (df_map["Intensity_4Class"] == "Death") |
        (df_map["Death_Count"] > 0)
    ).astype(int)

    df_map["is_serious"] = (
        (df_map["Severity_3Class"] == "Serious") |
        (df_map["Intensity_4Class"] == "Extensive Injury")
    ).astype(int)

    df_map["is_minor"] = (
        (df_map["Severity_3Class"] == "Minor") |
        (df_map["Intensity_4Class"] == "Minor Injury")
    ).astype(int)

    df_map["is_property_only"] = (
        (df_map["Intensity_4Class"] == "Vehicle Collision") &
        (df_map["Death_Count"] == 0) & (df_map["Injury_Count"] == 0)
    ).astype(int)

    # Aggregate by Road_ID
    road_agg = df_map.groupby("Road_ID").agg(
        total_accidents=("Accident_ID", "count"),
        fatal_accidents=("is_fatal", "sum"),
        grievous_accidents=("is_serious", "sum"),
        simple_injury_accidents=("is_minor", "sum"),
        property_damage_accidents=("is_property_only", "sum"),
        total_deaths=("Death_Count", "sum"),
        total_injuries=("Injury_Count", "sum"),
        night_accidents=("Is_Night_Time", "sum"),
        rush_hour_accidents=("Is_Rush_Hour", "sum"),
        vru_accidents=("Is_VRU", "sum"),
        mean_ml_high_risk_prob=("High_Risk_Probability", "mean"),
        mean_composite_risk=("Composite_Risk_Score", "mean")
    ).reset_index()

    # Merge back with road network properties
    road_level_df = gdf_roads.merge(road_agg, on="Road_ID", how="left")
    
    # Fill roads with zero accidents
    count_cols = [
        "total_accidents", "fatal_accidents", "grievous_accidents", "simple_injury_accidents",
        "property_damage_accidents", "total_deaths", "total_injuries",
        "night_accidents", "rush_hour_accidents", "vru_accidents"
    ]
    for c in count_cols:
        road_level_df[c] = road_level_df[c].fillna(0).astype(int)

    road_level_df["mean_ml_high_risk_prob"] = road_level_df["mean_ml_high_risk_prob"].fillna(0.20)
    road_level_df["mean_composite_risk"] = road_level_df["mean_composite_risk"].fillna(0.0)

    # Calculate Crash Density per km
    road_level_df["length_km"] = np.round(road_level_df["length_m"] / 1000.0, 3)
    road_level_df["accident_density_per_km"] = np.round(
        road_level_df["total_accidents"] / np.maximum(road_level_df["length_km"], 0.05), 2
    )

    # Calculate Equivalent Property Damage Only (EPDO) Severity Index
    # AASHTO Highway Safety Manual Formula: Fatal*12 + Grievous*6 + Minor*3 + PDO*1
    road_level_df["epdo_crash_score"] = (
        road_level_df["fatal_accidents"] * 12 +
        road_level_df["grievous_accidents"] * 6 +
        road_level_df["simple_injury_accidents"] * 3 +
        road_level_df["property_damage_accidents"] * 1
    )

    # Export static road level dataset
    road_level_csv_out = os.path.join(DATA_DIR, "road_level_dataset.csv")
    road_level_df.drop(columns=["geometry"]).to_csv(road_level_csv_out, index=False)
    print(f"  Saved Static Road-Level Dataset CSV : {road_level_csv_out}")
    print(f"    • Total Road Segments             : {len(road_level_df):,}")
    print(f"    • Segments with Recorded Crashes : {(road_level_df['total_accidents'] > 0).sum():,}")
    print(f"    • Road Segments with Fatalities   : {(road_level_df['fatal_accidents'] > 0).sum():,}")
    print(f"    • Max Crash Count on Single Road  : {road_level_df['total_accidents'].max():,} accidents")
    print(f"    • Total Deaths Across Network     : {road_level_df['total_deaths'].sum():,}")
    print(f"    • Mean EPDO Hazard Score          : {road_level_df['epdo_crash_score'].mean():.2f}")

    # 2. Construct Spatio-Temporal Panel Dataset (Phase 12 & 13)
    print("\n  ─── Phase 12 & 13: Constructing Spatio-Temporal Panel (Monthly Windows) ───")
    print("  Preventing Temporal Leakage: Lag features constructed strictly from prior time windows (T < t)...")

    # Extract Year-Month
    df_map["dt"] = pd.to_datetime(df_map["Accident_Date"], errors="coerce")
    df_map["year_month"] = df_map["dt"].dt.to_period("M").astype(str)
    
    # Focus on active years with dense records
    months = sorted([m for m in df_map["year_month"].dropna().unique() if m >= "2020-01" and m <= "2024-12"])
    if len(months) < 12:
        months = sorted(df_map["year_month"].dropna().unique().tolist())
    print(f"    Temporal Resolution : {len(months)} Monthly Windows ({months[0]} to {months[-1]})")

    # Group accidents by Road_ID and year_month
    monthly_crashes = df_map.groupby(["Road_ID", "year_month"]).size().reset_index(name="monthly_crash_count")

    # Build balanced panel: Active Roads x All Months
    active_roads = road_level_df[road_level_df["total_accidents"] > 0]["Road_ID"].unique()
    panel_records = []

    for rid in active_roads:
        r_meta = road_level_df[road_level_df["Road_ID"] == rid].iloc[0]
        r_hw = r_meta.get("highway", "primary")
        r_len = r_meta.get("length_m", 100.0)
        r_lanes = r_meta.get("lanes", 2.0)
        r_deg = r_meta.get("degree_centrality", 0.0)
        r_bet = r_meta.get("betweenness_centrality", 0.0)
        r_dist_int = r_meta.get("dist_to_nearest_intersection_m", 100.0)

        # Build monthly sequence
        r_monthly = monthly_crashes[monthly_crashes["Road_ID"] == rid].set_index("year_month")["monthly_crash_count"].to_dict()
        
        hist_counts = []
        for t_idx, m_str in enumerate(months):
            curr_crashes = r_monthly.get(m_str, 0)
            
            # STRICT TEMPORAL LEAKAGE PREVENTION:
            # All lag features computed ONLY from hist_counts (which only has records from t < t_idx)
            lag1 = hist_counts[-1] if len(hist_counts) >= 1 else 0
            lag3_mean = np.mean(hist_counts[-3:]) if len(hist_counts) >= 3 else (np.mean(hist_counts) if len(hist_counts) > 0 else 0.0)
            lag6_mean = np.mean(hist_counts[-6:]) if len(hist_counts) >= 6 else (np.mean(hist_counts) if len(hist_counts) > 0 else 0.0)
            cum_historical = sum(hist_counts)

            # Month cyclical encoding
            m_num = int(m_str.split("-")[1])
            m_sin = np.sin(2 * np.pi * m_num / 12.0)
            m_cos = np.cos(2 * np.pi * m_num / 12.0)

            panel_records.append({
                "Road_ID": rid,
                "Time_Window": m_str,
                "Month_Sin": np.round(m_sin, 4),
                "Month_Cos": np.round(m_cos, 4),
                "Highway_Type": r_hw,
                "Road_Length_m": r_len,
                "Lanes": r_lanes,
                "Degree_Centrality": r_deg,
                "Betweenness_Centrality": r_bet,
                "Dist_to_Nearest_Intersection_m": r_dist_int,
                "Lag1_Crashes": lag1,
                "Lag3_Mean_Crashes": np.round(lag3_mean, 2),
                "Lag6_Mean_Crashes": np.round(lag6_mean, 2),
                "Cumulative_Prior_Crashes": cum_historical,
                "Target_Accident_Count": curr_crashes,
                "Target_High_Risk_Binary": 1 if curr_crashes >= 5 else 0
            })

            # Append current AFTER computing lags for the step
            hist_counts.append(curr_crashes)

    df_panel = pd.DataFrame(panel_records)
    panel_csv_out = os.path.join(DATA_DIR, "spatiotemporal_road_dataset.csv")
    df_panel.to_csv(panel_csv_out, index=False)
    print(f"  Saved Spatio-Temporal Panel Dataset CSV : {panel_csv_out}")
    print(f"    • Panel Observations (Road x Month)   : {len(df_panel):,} records")
    print(f"    • Time Period Span                    : {months[0]} to {months[-1]}")
    print(f"    • High-Risk Road-Month Instances      : {(df_panel['Target_High_Risk_Binary'] == 1).sum():,}")

    # 3. Phase 14: Spatial vs Temporal Holdout Comparison Report
    print("\n  ─── Phase 14: Spatial vs Temporal Holdout Validation Analysis ───")
    mid_point = months[int(len(months)*0.75)]
    train_temporal = df_panel[df_panel["Time_Window"] <= mid_point]
    test_temporal  = df_panel[df_panel["Time_Window"] > mid_point]

    split_road_idx = int(len(active_roads) * 0.75)
    train_roads = active_roads[:split_road_idx]
    test_roads  = active_roads[split_road_idx:]
    train_spatial = df_panel[df_panel["Road_ID"].isin(train_roads)]
    test_spatial  = df_panel[df_panel["Road_ID"].isin(test_roads)]

    print(f"    Temporal Split (Train <= {mid_point} / Test > {mid_point}):")
    print(f"      • Train Set: {len(train_temporal):,} samples | Test Set: {len(test_temporal):,} samples")
    print(f"    Spatial Split (75% Roads Train / 25% Unseen Roads Holdout):")
    print(f"      • Train Set: {len(train_spatial):,} samples | Test Set: {len(test_spatial):,} samples")
    print(f"    Scientific Recommendation: Spatio-temporal block cross-validation ensures both temporal future forecasting and spatial road transferability.")

    return road_level_df, df_panel


if __name__ == "__main__":
    run_road_aggregation_and_spatiotemporal()
