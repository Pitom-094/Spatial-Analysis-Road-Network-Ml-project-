"""
run_full_pipeline.py
--------------------
Master orchestrator: Runs the complete Stage 3 spatial analysis pipeline
with all fixes applied. Execute this single script to regenerate everything.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 stdout
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
sys.path.insert(0, SCRIPTS_DIR)

t0 = time.time()

print("=" * 72)
print("  STAGE 3 — SPATIAL ANALYSIS, ROAD NETWORK INTEGRATION & GIS RISK MAP")
print("  Full Pipeline Re-execution with All Fixes Applied")
print("=" * 72)

# ─── PHASE 1-3: Spatial Validation & Accident Point Layer ─────────────
from spatial_validation import run_input_audit_and_validation
gdf_pts = run_input_audit_and_validation()

# ─── PHASE 4-5: OSM Road Network Extraction & QC ─────────────────────
from osm_download import run_osm_download_and_qc
gdf_roads, G = run_osm_download_and_qc()

# ─── PHASE 6-7: Accident-to-Road Spatial Matching ────────────────────
from accident_road_matching import run_accident_road_matching
df_map = run_accident_road_matching()

# ─── PHASE 8-9: Network Features & Intersection Analysis ────────────
from network_features import run_network_features_and_intersections
gdf_roads_feat, gdf_intersections = run_network_features_and_intersections()

# ─── PHASE 10: Spatial Hotspot Analysis ──────────────────────────────
from hotspot_analysis import run_hotspot_analysis
df_hotspot = run_hotspot_analysis()

# ─── PHASE 11-14: Road Aggregation & Spatio-Temporal Panel ──────────
from road_aggregation import run_road_aggregation_and_spatiotemporal
road_level_df, df_panel = run_road_aggregation_and_spatiotemporal()

# ─── PHASE 15-20: Risk Mapping, GNN Prep, QC & Report ───────────────
from risk_mapping import run_risk_mapping_and_gnn_prep
run_risk_mapping_and_gnn_prep()

# ─── PHASE 21: Reproducibility Config ───────────────────────────────
from reproducibility import write_reproducibility_config
write_reproducibility_config()

# ─── PHASE 22: Research Interpretation ───────────────────────────────
from research_interpretation import write_research_interpretation
write_research_interpretation()

elapsed = (time.time() - t0) / 60.0
print(f"\n{'=' * 72}")
print(f"  STAGE 3 PIPELINE COMPLETE — Total Time: {elapsed:.1f} minutes")
print(f"{'=' * 72}")
