"""
network_features.py
-------------------
PHASE 8 & 9: Road Network Feature Engineering & Intersection Analysis.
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
from shapely.geometry import Point, LineString
from shapely.strtree import STRtree
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_DIR, GRAPH_DIR, CRS_GEOGRAPHIC, CRS_PROJECTED
)


def run_network_features_and_intersections():
    print("\n" + "=" * 70)
    print("PHASE 8 & 9 – ROAD NETWORK FEATURE ENGINEERING & INTERSECTION ANALYSIS")
    print("=" * 70)

    roads_path = os.path.join(DATA_DIR, "osm_road_network.geojson")
    if not os.path.exists(roads_path):
        raise FileNotFoundError(f"Road network not found at {roads_path}")

    gdf_roads = gpd.read_file(roads_path)
    n_roads = len(gdf_roads)
    print(f"  Loaded Road Network Layer : {n_roads:,} segments")

    # 1. Build NetworkX Graph representation for topological centrality metrics
    print("  Building topological graph representation...")
    G = nx.Graph()
    gdf_roads_utm = gdf_roads.to_crs(CRS_PROJECTED)

    node_coords = {}
    node_to_id = {}
    node_counter = 0

    edge_nodes = []
    for idx, row in gdf_roads_utm.iterrows():
        geom = row.geometry
        coords = list(geom.coords)
        start_pt = (np.round(coords[0][0], 1), np.round(coords[0][1], 1))
        end_pt   = (np.round(coords[-1][0], 1), np.round(coords[-1][1], 1))

        if start_pt not in node_to_id:
            node_to_id[start_pt] = f"NODE_{node_counter:05d}"
            node_coords[node_to_id[start_pt]] = start_pt
            node_counter += 1
        if end_pt not in node_to_id:
            node_to_id[end_pt] = f"NODE_{node_counter:05d}"
            node_coords[node_to_id[end_pt]] = end_pt
            node_counter += 1

        u = node_to_id[start_pt]
        v = node_to_id[end_pt]
        edge_nodes.append((u, v))
        G.add_edge(u, v, road_id=row["Road_ID"], length=row.get("length_m", 100.0), highway=row.get("highway", "primary"))

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    print(f"    Graph Topology Built : {n_nodes:,} nodes, {n_edges:,} topological edges")

    # 2. Centrality & Topological Metrics
    print("  Calculating network centrality metrics (Degree, Betweenness, Closeness)...")
    degrees = dict(G.degree())
    degree_centrality = nx.degree_centrality(G)

    # Fast betweenness sampling if graph is large
    k_samples = min(500, n_nodes) if n_nodes > 500 else None
    betweenness = nx.betweenness_centrality(G, k=k_samples, weight="length", seed=42)
    closeness = nx.closeness_centrality(G, distance="length")

    # 3. Intersections Identification (Nodes with Degree >= 3)
    print("  Extracting intersection features (junction nodes with degree >= 3)...")
    intersection_records = []
    
    # Project back coordinates to geographic EPSG:4326 for intersection layer
    gdf_pts_temp = gpd.GeoDataFrame(
        [{"node_id": nid, "geometry": Point(xy[0], xy[1])} for nid, xy in node_coords.items()],
        crs=CRS_PROJECTED
    ).to_crs(CRS_GEOGRAPHIC)

    for idx, row in gdf_pts_temp.iterrows():
        nid = row["node_id"]
        deg = degrees.get(nid, 1)
        if deg >= 3:
            j_type = "Roundabout / Complex Intersection" if deg >= 5 else ("4-Way Intersection" if deg == 4 else "3-Way / T-Junction")
            intersection_records.append({
                "Intersection_ID": f"INT_{len(intersection_records)+1:05d}",
                "Node_ID": nid,
                "Node_Degree": deg,
                "Junction_Type": j_type,
                "Degree_Centrality": np.round(degree_centrality.get(nid, 0.0), 5),
                "Betweenness_Centrality": np.round(betweenness.get(nid, 0.0), 5),
                "Closeness_Centrality": np.round(closeness.get(nid, 0.0), 5),
                "geometry": row.geometry
            })

    gdf_intersections = gpd.GeoDataFrame(intersection_records, crs=CRS_GEOGRAPHIC)
    print(f"    Total Intersections Identified : {len(gdf_intersections):,}")
    print(f"      • 3-Way / T-Junctions         : {(gdf_intersections['Node_Degree'] == 3).sum():,}")
    print(f"      • 4-Way Cross Intersections   : {(gdf_intersections['Node_Degree'] == 4).sum():,}")
    print(f"      • Multi-Leg Rotary Complexes  : {(gdf_intersections['Node_Degree'] >= 5).sum():,}")

    # Export intersection_features.geojson
    int_geojson_out = os.path.join(DATA_DIR, "intersection_features.geojson")
    gdf_intersections.to_file(int_geojson_out, driver="GeoJSON")
    print(f"  Saved Intersection Features GeoJSON : {int_geojson_out}")

    # 4. Map Intersection Proximity & Centrality to Road Segments
    print("  Attaching network metrics and intersection proximity to road segments...")
    gdf_int_utm = gdf_intersections.to_crs(CRS_PROJECTED)
    int_geoms = list(gdf_int_utm.geometry)
    int_tree = STRtree(int_geoms)

    road_midpoints_utm = [geom.interpolate(0.5, normalized=True) for geom in gdf_roads_utm.geometry]
    nearest_int_idx = int_tree.nearest(road_midpoints_utm)

    dist_to_int_m = []
    deg_cent_road = []
    bet_cent_road = []
    cls_cent_road = []
    avg_deg_road  = []

    for i, (u, v) in enumerate(edge_nodes):
        mid_pt = road_midpoints_utm[i]
        nearest_int_geom = int_geoms[nearest_int_idx[i]]
        d = mid_pt.distance(nearest_int_geom)
        dist_to_int_m.append(np.round(d, 2))

        # Node average metrics
        avg_deg = (degrees.get(u, 1) + degrees.get(v, 1)) / 2.0
        deg_c   = (degree_centrality.get(u, 0) + degree_centrality.get(v, 0)) / 2.0
        bet_c   = (betweenness.get(u, 0) + betweenness.get(v, 0)) / 2.0
        cls_c   = (closeness.get(u, 0) + closeness.get(v, 0)) / 2.0

        avg_deg_road.append(np.round(avg_deg, 2))
        deg_cent_road.append(np.round(deg_c, 5))
        bet_cent_road.append(np.round(bet_c, 5))
        cls_cent_road.append(np.round(cls_c, 5))

    # Add features to gdf_roads
    gdf_roads["node_degree_avg"] = avg_deg_road
    gdf_roads["degree_centrality"] = deg_cent_road
    gdf_roads["betweenness_centrality"] = bet_cent_road
    gdf_roads["closeness_centrality"] = cls_cent_road
    gdf_roads["dist_to_nearest_intersection_m"] = dist_to_int_m

    # Local Road Density (1 km buffer density in m/km^2)
    # Fast spatial index counting of neighboring segments within 1 km
    road_tree = STRtree(list(gdf_roads_utm.geometry))
    density_1km_count = []
    for mid_pt in road_midpoints_utm:
        buf_1km = mid_pt.buffer(1000.0)
        neighbors = road_tree.query(buf_1km)
        density_1km_count.append(len(neighbors))
    gdf_roads["nearby_road_density_1km"] = density_1km_count

    # Overwrite updated osm_road_network.geojson with engineered network features
    gdf_roads.to_file(roads_path, driver="GeoJSON")
    print(f"  Updated Road Network with Engineered Network Features : {roads_path}")
    print(f"    • Avg Degree Centrality      : {np.mean(deg_cent_road):.5f}")
    print(f"    • Avg Betweenness Centrality : {np.mean(bet_cent_road):.5f}")
    print(f"    • Mean Distance to Junction  : {np.mean(dist_to_int_m):.2f} meters")

    return gdf_roads, gdf_intersections


if __name__ == "__main__":
    run_network_features_and_intersections()
