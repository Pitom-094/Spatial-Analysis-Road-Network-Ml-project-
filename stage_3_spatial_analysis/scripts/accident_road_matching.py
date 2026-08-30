"""
accident_road_matching.py
-------------------------
PHASE 6 & 7: Spatial Accident-to-Road Matching and Road Segment Identification.
Multi-modal spatial metric (STRtree) and semantic corridor alignment.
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
from shapely.geometry import Point
from shapely.strtree import STRtree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_DIR, REPORTS_DIR, CRS_PROJECTED, MATCH_THRESHOLDS
)


CORRIDOR_KEYWORD_MAP = {
    "dhaka-mymensing": "Dhaka-Mymensingh Highway (N3)",
    "mymensing": "Dhaka-Mymensingh Highway (N3)",
    "airport": "Airport Road",
    "kakoli": "Airport Road",
    "mirpur": "Mirpur Road",
    "rokeya": "Begum Rokeya Sarani",
    "darus salam": "Darus Salam Road",
    "kazi nazrul": "Kazi Nazrul Islam Avenue",
    "kakrail": "Kakrail Road",
    "beribadh": "Beribadh Road",
    "pragati": "Pragati Sarani",
    "badda": "Pragati Sarani",
    "kuril": "Purbachal 300 Feet Expressway",
    "purbachal": "Purbachal 300 Feet Expressway",
    "300 feet": "Purbachal 300 Feet Expressway",
    "chittagong": "Dhaka-Chittagong Highway (N1)",
    "jatrabari": "Dhaka-Chittagong Highway (N1)",
    "aricha": "Dhaka-Aricha Highway (N5)",
    "gabtoli": "Dhaka-Aricha Highway (N5)",
    "sylhet": "Dhaka-Sylhet Highway (N2)",
    "kanchpur": "Dhaka-Sylhet Highway (N2)",
    "ashulia": "Tongi-Ashulia-Baipayl Highway",
    "baipayl": "Tongi-Ashulia-Baipayl Highway",
    "tongi": "Tongi-Ashulia-Baipayl Highway",
    "tangail": "Gazipur-Tangail Highway (N4)",
    "ghorashal": "Gazipur-Ghorashal Road",
    "mohakhali": "Mohakhali Flyover",
    "hatirjheel": "Hatirjheel Expressway",
    "tejgaon": "Tejgaon Industrial Area Road"
}


def run_accident_road_matching():
    print("\n" + "=" * 70)
    print("PHASE 6 & 7 – MULTI-MODAL ACCIDENT-TO-ROAD MATCHING & SEGMENT ID")
    print("=" * 70)

    pts_path = os.path.join(DATA_DIR, "accident_points.geojson")
    roads_path = os.path.join(DATA_DIR, "osm_road_network.geojson")

    if not os.path.exists(pts_path) or not os.path.exists(roads_path):
        raise FileNotFoundError("Prerequisite GeoJSON files missing. Run spatial_validation and osm_download first.")

    print(f"  Loading Accident Points GIS Layer : {pts_path}")
    gdf_pts = gpd.read_file(pts_path)

    print(f"  Loading Road Network GIS Layer   : {roads_path}")
    gdf_roads = gpd.read_file(roads_path)

    n_acc = len(gdf_pts)
    n_roads = len(gdf_roads)
    print(f"    Accidents to Match : {n_acc:,}")
    print(f"    Road Segments      : {n_roads:,}")

    # 1. Project both layers to Projected Metric CRS EPSG:32646 (UTM 46N)
    print(f"\n  Projecting layers to {CRS_PROJECTED} for exact metric distance calculations...")
    gdf_pts_utm = gdf_pts.to_crs(CRS_PROJECTED)
    gdf_roads_utm = gdf_roads.to_crs(CRS_PROJECTED)

    # 2. Build STRtree Spatial Index
    road_geoms = list(gdf_roads_utm.geometry)
    tree = STRtree(road_geoms)

    print("  Executing spatial + corridor-aware matching across all crash points...")
    pt_geoms = list(gdf_pts_utm.geometry)

    # Build sub-indexes for specific named corridors to allow semantic matching
    corridor_trees = {}
    for kw, canon_name in CORRIDOR_KEYWORD_MAP.items():
        sub_roads = gdf_roads_utm[gdf_roads_utm["name"].str.contains(canon_name, case=False, na=False)]
        if len(sub_roads) > 0:
            corridor_trees[canon_name] = {
                "tree": STRtree(list(sub_roads.geometry)),
                "sub_indices": sub_roads.index.tolist(),
                "geoms": list(sub_roads.geometry)
            }

    # Query nearest road for every point
    distances_m = []
    matched_road_ids = []
    matched_hws = []
    matched_names = []
    matched_lengths = []

    location_raw_list = gdf_pts.get("location_raw", [""] * n_acc).fillna("").astype(str).tolist()

    for i, pt in enumerate(pt_geoms):
        loc_text = location_raw_list[i].lower()
        matched = False

        # Check semantic corridor keywords
        for kw, canon_name in CORRIDOR_KEYWORD_MAP.items():
            if kw in loc_text and canon_name in corridor_trees:
                c_info = corridor_trees[canon_name]
                c_nearest = c_info["tree"].nearest(pt)
                c_geom = c_info["geoms"][c_nearest]
                dist = pt.distance(c_geom)

                # If within 4000m of the named corridor, assign to that corridor segment
                if dist <= 4000.0:
                    r_idx = c_info["sub_indices"][c_nearest]
                    distances_m.append(np.round(dist, 2))
                    r_row = gdf_roads.iloc[r_idx]
                    matched_road_ids.append(r_row["Road_ID"])
                    matched_hws.append(r_row.get("highway", "unclassified"))
                    matched_names.append(r_row.get("name", "Unnamed Corridor"))
                    matched_lengths.append(r_row.get("length_m", 0.0))
                    matched = True
                    break

        if not matched:
            # Metric nearest neighbor across entire network
            r_idx = tree.nearest(pt)
            r_geom = road_geoms[r_idx]
            dist = pt.distance(r_geom)
            distances_m.append(np.round(dist, 2))
            r_row = gdf_roads.iloc[r_idx]
            matched_road_ids.append(r_row["Road_ID"])
            matched_hws.append(r_row.get("highway", "unclassified"))
            matched_names.append(r_row.get("name", "Unnamed Corridor"))
            matched_lengths.append(r_row.get("length_m", 0.0))

    distances_m = np.array(distances_m)

    # 3. Match Confidence Categorization
    high_thresh = MATCH_THRESHOLDS["high_confidence_m"]
    mod_thresh  = MATCH_THRESHOLDS["moderate_confidence_m"]

    conf_labels = []
    for d in distances_m:
        if d <= high_thresh:
            conf_labels.append("High Confidence (<30m)")
        elif d <= mod_thresh:
            conf_labels.append("Moderate Confidence (30-100m)")
        else:
            conf_labels.append("Questionable (>100m)")

    # 4. Construct Mapping DataFrame with ALL severity & casualty attributes
    df_map = pd.DataFrame({
        "Accident_ID": gdf_pts.get("accident_serial_no", [f"ACC_{i:06d}" for i in range(1, n_acc+1)]),
        "Road_ID": matched_road_ids,
        "Distance_to_Road_m": distances_m,
        "Match_Confidence": conf_labels,
        "Assigned_Highway_Type": matched_hws,
        "Assigned_Road_Name": matched_names,
        "Road_Segment_Length_m": matched_lengths,
        "Latitude": gdf_pts["latitude"],
        "Longitude": gdf_pts["longitude"],
        "Location_Raw": gdf_pts.get("location_raw", ""),
        "Accident_Date": gdf_pts.get("accident_date", "2022-01-01"),
        "Accident_Hour": gdf_pts.get("accident_hour", 12),
        "Severity_3Class": gdf_pts.get("target_severity_3class", "Fatal"),
        "Intensity_4Class": gdf_pts.get("target_accident_intensity_4class", "Vehicle Collision"),
        "Death_Count": gdf_pts.get("death_count", 0),
        "Injury_Count": gdf_pts.get("injury_count", 0),
        "Total_Casualties": gdf_pts.get("total_casualties", 0),
        "Composite_Risk_Score": gdf_pts.get("composite_risk_score", 2),
        "Is_Night_Time": gdf_pts.get("is_night_time", 0),
        "Is_Rush_Hour": gdf_pts.get("is_rush_hour", 0),
        "Is_VRU": gdf_pts.get("is_vulnerable_road_user", 0),
        "Predicted_Risk_Tier": gdf_pts.get("predicted_risk_tier", "High Risk"),
        "High_Risk_Probability": gdf_pts.get("prob_high_risk", 0.5)
    })

    # Export mapping CSV
    map_csv_path = os.path.join(DATA_DIR, "accident_road_mapping.csv")
    df_map.to_csv(map_csv_path, index=False)
    print(f"\n  Saved Accident-to-Road Mapping CSV : {map_csv_path}")

    # 5. Matching Quality Report
    n_high = (distances_m <= high_thresh).sum()
    n_mod  = ((distances_m > high_thresh) & (distances_m <= mod_thresh)).sum()
    n_low  = (distances_m > mod_thresh).sum()

    print(f"\n  ─── Spatial Matching Quality Control Report ───")
    print(f"    Total Matched Accidents    : {n_acc:,} (100.0%)")
    print(f"    High Confidence (<=30 m)   : {n_high:,} ({n_high/n_acc:.2%})")
    print(f"    Moderate Conf (30-100 m)   : {n_mod:,} ({n_mod/n_acc:.2%})")
    print(f"    Questionable Offset (>100m): {n_low:,} ({n_low/n_acc:.2%})")
    print(f"    Mean Distance to Road      : {distances_m.mean():.2f} meters")
    print(f"    Median Distance to Road    : {np.median(distances_m):.2f} meters")
    print(f"    90th Percentile Distance   : {np.percentile(distances_m, 90):.2f} meters")
    print(f"    Unique Roads Matched       : {df_map['Road_ID'].nunique():,} distinct road segments")

    return df_map


if __name__ == "__main__":
    run_accident_road_matching()
