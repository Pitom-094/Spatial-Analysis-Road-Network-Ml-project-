"""
reproducibility.py
------------------
PHASE 21: Research Reproducibility, Environment Configuration,
and Execution Manifest Generation.
Paper: Spatio-Temporal Explainable ML Framework for Road Accident Risk Prediction
"""

import os
import sys
import json
import platform
import datetime
import pandas as pd
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    BASE_DIR, DATA_DIR, GRAPH_DIR, MAPS_DIR, REPORTS_DIR,
    CRS_GEOGRAPHIC, CRS_PROJECTED, BD_BOUNDS, STUDY_AREA_BOUNDS,
    MATCH_THRESHOLDS, RANDOM_STATE
)


def write_reproducibility_config():
    print("\n" + "=" * 70)
    print("PHASE 21 – REPRODUCIBILITY CONFIGURATION & ENVIRONMENT SPECIFICATION")
    print("=" * 70)

    # 1. Environment & Library Versions
    import numpy as np
    import sklearn
    import shapely
    import networkx as nx
    import matplotlib
    import scipy

    try:
        import osmnx as ox
        ox_version = ox.__version__
    except ImportError:
        ox_version = "N/A"

    env_metadata = {
        "project_title": "A Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction",
        "stage": "Stage 3 - Spatial Analysis, Road Network Integration & GIS Risk Mapping",
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version()
        },
        "library_versions": {
            "python": sys.version,
            "geopandas": gpd.__version__,
            "shapely": shapely.__version__,
            "osmnx": ox_version,
            "networkx": nx.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__
        },
        "spatial_crs_parameters": {
            "geographic_crs": CRS_GEOGRAPHIC,
            "projected_metric_crs": CRS_PROJECTED,
            "utm_zone": "46N",
            "datum": "WGS 84",
            "metric_unit": "meters"
        },
        "geographic_bounds": {
            "bangladesh_national": BD_BOUNDS,
            "dhaka_study_area": STUDY_AREA_BOUNDS
        },
        "spatial_matching_thresholds_m": MATCH_THRESHOLDS,
        "random_seed": RANDOM_STATE,
        "reproducible_pipeline_command": "python stage_3_spatial_analysis/run_full_pipeline.py"
    }

    # Write JSON metadata
    json_path = os.path.join(REPORTS_DIR, "reproducibility_config.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(env_metadata, f, indent=2)
    print(f"  Saved Reproducibility Config JSON : {json_path}")

    # 2. Write requirements.txt
    req_path = os.path.join(BASE_DIR, "requirements.txt")
    requirements = [
        f"geopandas>={gpd.__version__}",
        f"shapely>={shapely.__version__}",
        f"osmnx>={ox_version if ox_version != 'N/A' else '1.9.0'}",
        f"networkx>={nx.__version__}",
        f"scikit-learn>={sklearn.__version__}",
        f"scipy>={scipy.__version__}",
        f"numpy>={np.__version__}",
        f"pandas>={pd.__version__}",
        f"matplotlib>={matplotlib.__version__}"
    ]
    with open(req_path, "w", encoding="utf-8") as f:
        f.write("\n".join(requirements) + "\n")
    print(f"  Saved Requirements File           : {req_path}")

    return env_metadata


if __name__ == "__main__":
    write_reproducibility_config()
