"""
config.py
---------
Configuration parameters for STAGE 3: Spatial Analysis, Road Network Integration, and GIS Risk Mapping.
Research Project: Spatio-Temporal Explainable ML for Road Accident Risk Prediction
"""

import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

DATA_DIR    = os.path.join(BASE_DIR, "data")
GRAPH_DIR   = os.path.join(BASE_DIR, "graph")
MAPS_DIR    = os.path.join(BASE_DIR, "maps")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")

# Input files
INPUT_ACCIDENT_CSV = os.path.join(PROJECT_ROOT, "cleaned_accident_dataset.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "project", "models")

# Coordinate Reference Systems
CRS_GEOGRAPHIC = "EPSG:4326"   # WGS 84 (Latitude / Longitude)
CRS_PROJECTED  = "EPSG:32646"  # WGS 84 / UTM Zone 46N (Metric, standard for Dhaka / Bangladesh)

# Geographic Bounding Boxes
# Bangladesh National Bounds
BD_BOUNDS = {
    "min_lat": 20.50,
    "max_lat": 26.70,
    "min_lon": 88.00,
    "max_lon": 92.70
}

# Study Area: Greater Dhaka Metropolitan & Northern Highway Corridor (Gazipur / Mymensingh Road)
STUDY_AREA_BOUNDS = {
    "min_lat": 23.60,
    "max_lat": 24.45,
    "min_lon": 90.30,
    "max_lon": 90.65
}

# Road Network Filter
OSM_HIGHWAY_TYPES = [
    'motorway', 'trunk', 'primary', 'secondary', 'tertiary',
    'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link',
    'unclassified', 'residential'
]

# Spatial Matching Thresholds (in meters)
MATCH_THRESHOLDS = {
    "high_confidence_m": 30.0,       # Within standard road carriageway width + GPS variance
    "moderate_confidence_m": 100.0,  # Nearby access road / junction offset
    "low_confidence_m": 250.0        # Far offset / highway median
}

# Plot styling
DPI = 300
FIG_FORMAT = "png"
RANDOM_STATE = 42
TARGET_NAMES = ["Low Risk", "Medium Risk", "High Risk"]
