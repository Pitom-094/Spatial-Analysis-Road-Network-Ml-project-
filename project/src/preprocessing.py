"""
preprocessing.py
----------------
Enhanced Multimodal Preprocessing & Feature Engineering Pipeline
Paper: Spatio-Temporal Explainable ML for Road Accident Risk Prediction
"""

import os, sys, pickle, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    CLEANED_CSV, TARGET_COL, TARGET_NAMES, TEST_SIZE,
    RANDOM_STATE, MODELS_DIR, TABLES_DIR
)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)


def build_enhanced_features(csv_path=CLEANED_CSV):
    """
    Construct rich multimodal feature matrix from raw cleaned accident dataset.
    Combines:
      1. Spatial-temporal features (cyclical hour/month/dow, coordinates, cluster IDs)
      2. Infrastructure & Traffic control features
      3. Atmospheric weather & illumination condition dummies
      4. Vehicle collision topology pairs
      5. Domain risk interaction indicators
      6. Text NLP features from accident narrative (TF-IDF sublinear n-grams)
    """
    print("=" * 65)
    print("PHASE 1 & 3 – MULTIMODAL FEATURE ENGINEERING & PREPROCESSING")
    print("=" * 65)

    df = pd.read_csv(csv_path)
    print(f"  Loaded dataset : {df.shape[0]:,} records × {df.shape[1]} raw attributes")

    # ── 1. Target Formulation (3-Tier Risk Index) ───────────────────────────
    # High Risk (2): Fatalities or Extensive Severe Injuries
    # Medium Risk (1): Minor Injuries
    # Low Risk (0): Property Damage / Vehicle Collision
    def map_risk_tier(intensity):
        if intensity in ['Death', 'Extensive Injury']:
            return 2 # High Risk
        elif intensity == 'Minor Injury':
            return 1 # Medium Risk
        else:
            return 0 # Low Risk

    df[TARGET_COL] = df['target_accident_intensity_4class'].apply(map_risk_tier)

    print("\n  Target Distribution (3-Tier Risk):")
    vc = df[TARGET_COL].value_counts().sort_index()
    for cls_id, cnt in vc.items():
        label = TARGET_NAMES[int(cls_id)]
        print(f"    [{cls_id}] {label:12s}: {cnt:6,}  ({cnt/len(df):.2%})")

    # ── 2. Narrative NLP Feature Extraction (TF-IDF) ────────────────────────
    print("\n  Extracting NLP features from Accident Narrative (150 n-grams)...")
    tfidf = TfidfVectorizer(max_features=150, ngram_range=(1, 2), sublinear_tf=True, stop_words='english')
    X_text = tfidf.fit_transform(df['accident_narrative'].fillna('')).toarray()
    text_feat_names = [f"tfidf_{w.replace(' ', '_')}" for w in tfidf.get_feature_names_out()]

    # ── 3. Vehicle Collision Configuration Dummies ─────────────────────────
    v_dummies = pd.get_dummies(df['vehicle_info'].fillna('Unknown'), prefix='veh_col', drop_first=True, dtype=float)

    # ── 4. Spatial Corridor Frequency Encoding ──────────────────────────────
    loc_counts = df['location_raw'].value_counts()
    df['loc_freq'] = df['location_raw'].map(loc_counts).fillna(1).astype(float)

    # ── 5. Cyclical Temporal Features ───────────────────────────────────────
    df['hour_sin'] = np.sin(2 * np.pi * df['accident_hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['accident_hour'] / 24.0)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12.0)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12.0)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7.0)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7.0)

    # ── 6. Domain Risk Interactions ─────────────────────────────────────────
    df['night_hazard'] = (df['is_night_time'] * df['environmental_hazard_score']).astype(float)
    df['vru_hazard'] = (df['is_vulnerable_road_user'] * df['environmental_hazard_score']).astype(float)
    df['rush_uncontrolled'] = (df['is_rush_hour'] * (df['traffic_control_type'] == 'Uncontrolled')).astype(float)
    df['vru_night'] = (df['is_vulnerable_road_user'] * df['is_night_time']).astype(float)

    # ── 7. Categorical Dummies ──────────────────────────────────────────────
    cat_cols = [
        'season', 'time_period', 'spatial_cluster_id', 'weather_condition',
        'lighting_condition', 'road_classification', 'junction_type',
        'traffic_control_type', 'victim_category', 'road_surface_condition',
        'driver_age_group'
    ]
    df_cat_dummies = pd.get_dummies(df[cat_cols], drop_first=True, dtype=float)

    # ── 8. Continuous Numerical Features ───────────────────────────────────
    num_cols = [
        'accident_hour', 'latitude', 'longitude', 'driver_age',
        'vehicle_count', 'environmental_hazard_score', 'is_rush_hour',
        'is_night_time', 'is_vulnerable_road_user', 'is_weekend_bd',
        'loc_freq', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
        'dow_sin', 'dow_cos', 'night_hazard', 'vru_hazard', 'rush_uncontrolled', 'vru_night'
    ]

    # Combine into full feature matrix X
    X_num = df[num_cols].values.astype(float)
    X_cat = df_cat_dummies.values.astype(float)
    X_veh = v_dummies.values.astype(float)

    X_all = np.hstack([X_num, X_cat, X_veh, X_text])
    y_all = df[TARGET_COL].values.astype(int)

    all_feature_names = (
        num_cols +
        df_cat_dummies.columns.tolist() +
        v_dummies.columns.tolist() +
        text_feat_names
    )

    print(f"\n  Final Constructed Feature Matrix : {X_all.shape[0]:,} samples × {X_all.shape[1]} features")

    # ── 9. Train / Test Splitting ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
    )
    # Further partition train into train (80%) and validation (20% of train)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_STATE, stratify=y_train
    )

    print(f"\n  Dataset Partitions:")
    print(f"    Train Set : {X_train.shape[0]:6,} samples  ({X_train.shape[0]/len(df):.1%})")
    print(f"    Val Set   : {X_val.shape[0]:6,} samples  ({X_val.shape[0]/len(df):.1%})")
    print(f"    Test Set  : {X_test.shape[0]:6,} samples  ({X_test.shape[0]/len(df):.1%})")

    # ── 10. StandardScaler for Continuous Features ───────────────────────────
    scaler = StandardScaler()
    n_num = len(num_cols)
    X_train[:, :n_num] = scaler.fit_transform(X_train[:, :n_num])
    X_val[:, :n_num]   = scaler.transform(X_val[:, :n_num])
    X_test[:, :n_num]  = scaler.transform(X_test[:, :n_num])

    # ── 11. Class Weights Calculation ───────────────────────────────────────
    classes = np.unique(y_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw_dict = dict(zip(classes.tolist(), cw.tolist()))
    sample_weights = np.array([cw_dict[y] for y in y_train])
    print(f"\n  Balanced Class Weights: {cw_dict}")

    # ── 12. Save Serialized Preprocessors ───────────────────────────────────
    with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "wb") as f:
        pickle.dump({"scaler": scaler, "n_num": n_num, "tfidf": tfidf}, f)
    with open(os.path.join(MODELS_DIR, "feature_list.pkl"), "wb") as f:
        pickle.dump(all_feature_names, f)
    print(f"  Saved artifacts: preprocessor.pkl, feature_list.pkl → {MODELS_DIR}")

    return (X_train, X_val, X_test,
            y_train, y_val, y_test,
            all_feature_names, cw_dict, sample_weights)


def run_preprocessing():
    return build_enhanced_features()


if __name__ == "__main__":
    run_preprocessing()
