"""
predict.py
----------
Phase 13 – Real-Time Road Accident Risk Inference Script
Paper: Spatio-Temporal Explainable ML for Road Accident Risk Prediction

Usage:
    python predict.py --hour 22 --weather Rainy --lighting Night \
                      --junction T-Junction --traffic Uncontrolled \
                      --victim Motorcyclist --age 23 --lat 23.831 --lon 90.424 \
                      --vehicle "Truck - Motorcycle collision" \
                      --narrative "Motorcycle collided head-on with heavy truck on wet highway at night resulting in critical trauma"
"""

import argparse
import pickle
import numpy as np
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
TARGET_NAMES = ["Low Risk", "Medium Risk", "High Risk"]


def load_artifacts():
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
        payload = pickle.load(f)
    model = payload["model"]
    model_name = payload["name"]

    with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "rb") as f:
        prep = pickle.load(f)
    scaler  = prep["scaler"]
    n_num   = prep["n_num"]
    tfidf   = prep["tfidf"]

    with open(os.path.join(MODELS_DIR, "feature_list.pkl"), "rb") as f:
        feature_cols = pickle.load(f)

    return model, model_name, scaler, n_num, tfidf, feature_cols


def build_input_vector(hour=21, weather="Rainy", lighting="Night",
                       junction="T-Junction", traffic="Uncontrolled",
                       victim="Motorcyclist", age=24, lat=23.831, lon=90.424,
                       road_class="National Highway", road_surface="Wet",
                       vehicle="Truck - Motorcycle collision",
                       narrative="", scaler=None, n_num=21, tfidf=None, feature_cols=None):
    """Construct full multimodal feature vector matching the model schema."""
    col_map = {c: i for i, c in enumerate(feature_cols)}
    x = np.zeros(len(feature_cols), dtype=float)

    def set_val(col, val):
        if col in col_map:
            x[col_map[col]] = float(val)

    # 1. Continuous / Numerical features
    env_score = (1.0 if weather in ["Rainy", "Foggy", "Overcast"] else 0.0) + \
                (1.0 if lighting in ["Night", "Dusk", "Dawn"] else 0.0)
    is_night  = 1.0 if (hour >= 18 or hour < 6) else 0.0
    is_rush   = 1.0 if (7 <= hour <= 10 or 16 <= hour <= 20) else 0.0
    is_vru    = 1.0 if victim in ["Motorcyclist", "Pedestrian", "Rickshaw Puller", "Cyclist"] else 0.0

    set_val("accident_hour", hour)
    set_val("latitude", lat)
    set_val("longitude", lon)
    set_val("driver_age", age)
    set_val("vehicle_count", 2.0)
    set_val("environmental_hazard_score", env_score)
    set_val("is_rush_hour", is_rush)
    set_val("is_night_time", is_night)
    set_val("is_vulnerable_road_user", is_vru)
    set_val("is_weekend_bd", 0.0)
    set_val("loc_freq", 25.0)

    # Cyclical temporal
    set_val("hour_sin", np.sin(2 * np.pi * hour / 24.0))
    set_val("hour_cos", np.cos(2 * np.pi * hour / 24.0))
    set_val("month_sin", np.sin(2 * np.pi * 6 / 12.0))
    set_val("month_cos", np.cos(2 * np.pi * 6 / 12.0))
    set_val("dow_sin", np.sin(2 * np.pi * 3 / 7.0))
    set_val("dow_cos", np.cos(2 * np.pi * 3 / 7.0))

    # Interactions
    set_val("night_hazard", is_night * env_score)
    set_val("vru_hazard", is_vru * env_score)
    set_val("rush_uncontrolled", is_rush * (1.0 if traffic == "Uncontrolled" else 0.0))
    set_val("vru_night", is_vru * is_night)

    # 2. Categorical Dummy Mappings
    cat_mappings = {
        "weather_condition": weather,
        "lighting_condition": lighting,
        "junction_type": junction,
        "traffic_control_type": traffic,
        "victim_category": victim,
        "road_classification": road_class,
        "road_surface_condition": road_surface,
        "veh_col": vehicle
    }

    # Derive age group
    if age < 21:
        cat_mappings["driver_age_group"] = "Young Novice (<21)"
    elif age <= 30:
        cat_mappings["driver_age_group"] = "Young Adult (21-30)"
    elif age > 50:
        cat_mappings["driver_age_group"] = "Senior (>50)"
    else:
        cat_mappings["driver_age_group"] = "Middle-Aged (31-50)"

    # Derive time period
    if hour < 6:
        cat_mappings["time_period"] = "Late Night/Dawn (00:00-06:00)"
    elif hour < 12:
        cat_mappings["time_period"] = "Morning (06:00-12:00)"
    elif hour < 18:
        cat_mappings["time_period"] = "Afternoon (12:00-18:00)"
    else:
        cat_mappings["time_period"] = "Night (18:00-24:00)"

    for prefix, val in cat_mappings.items():
        if val is not None:
            col_name = f"{prefix}_{val}"
            set_val(col_name, 1.0)

    # 3. Scale numerical slice
    x[:n_num] = scaler.transform(x[:n_num].reshape(1, -1))[0]

    # 4. Text NLP features from narrative
    if narrative and tfidf is not None:
        text_vec = tfidf.transform([narrative]).toarray()[0]
        text_names = [f"tfidf_{w.replace(' ', '_')}" for w in tfidf.get_feature_names_out()]
        for tn, tv in zip(text_names, text_vec):
            set_val(tn, tv)

    return x.reshape(1, -1)


def predict(hour=21, weather="Rainy", lighting="Night",
            junction="T-Junction", traffic="Uncontrolled",
            victim="Motorcyclist", age=24, lat=23.831, lon=90.424,
            road_class="National Highway", road_surface="Wet",
            vehicle="Truck - Motorcycle collision",
            narrative="Motorcycle collided with truck at high speed on wet highway"):

    model, model_name, scaler, n_num, tfidf, feature_cols = load_artifacts()

    x_vec = build_input_vector(
        hour=hour, weather=weather, lighting=lighting, junction=junction,
        traffic=traffic, victim=victim, age=age, lat=lat, lon=lon,
        road_class=road_class, road_surface=road_surface, vehicle=vehicle,
        narrative=narrative, scaler=scaler, n_num=n_num, tfidf=tfidf,
        feature_cols=feature_cols
    )

    y_pred  = model.predict(x_vec)[0]
    y_proba = model.predict_proba(x_vec)[0]

    risk_label = TARGET_NAMES[int(y_pred)]
    risk_prob  = float(y_proba[int(y_pred)])
    high_risk_prob = float(y_proba[2])

    print("\n" + "=" * 62)
    print(f"  SPATIO-TEMPORAL ROAD ACCIDENT RISK PREDICTION")
    print(f"  Inference Model : {model_name}")
    print("=" * 62)
    print(f"  Scenario Input Parameters:")
    print(f"    Time of Day  : {hour:02d}:00 (Nighttime = {'Yes' if hour>=18 or hour<6 else 'No'})")
    print(f"    Atmosphere   : {weather} | Lighting: {lighting}")
    print(f"    Road Network : {junction} | Control: {traffic}")
    print(f"    Victim / Age : {victim} (Age: {age})")
    print(f"    Vehicle Type : {vehicle}")
    print(f"    Coordinates  : ({lat:.4f}°N, {lon:.4f}°E)")
    print(f"    Narrative    : \"{narrative}\"")
    print(f"\n  ★  Predicted Risk Level       : {risk_label.upper()}")
    print(f"  ★  High-Risk Crash Probability: {high_risk_prob:.1%}")
    print(f"\n  Full Class Probability Breakdown:")
    for i, (name, prob) in enumerate(zip(TARGET_NAMES, y_proba)):
        bar = "█" * int(prob * 32)
        print(f"    [{i}] {name:12s}: {prob:6.2%}  {bar}")
    print("=" * 62)

    return {
        "predicted_risk": risk_label,
        "high_risk_probability": round(high_risk_prob, 4),
        "class_probabilities": {n: round(p, 4) for n, p in zip(TARGET_NAMES, y_proba)},
        "model": model_name
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Road Accident Risk Prediction CLI")
    parser.add_argument("--hour",      type=int,   default=21)
    parser.add_argument("--weather",   type=str,   default="Rainy")
    parser.add_argument("--lighting",  type=str,   default="Night")
    parser.add_argument("--junction",  type=str,   default="T-Junction")
    parser.add_argument("--traffic",   type=str,   default="Uncontrolled")
    parser.add_argument("--victim",    type=str,   default="Motorcyclist")
    parser.add_argument("--age",       type=int,   default=24)
    parser.add_argument("--lat",       type=float, default=23.831)
    parser.add_argument("--lon",       type=float, default=90.424)
    parser.add_argument("--road_class",type=str,   default="National Highway")
    parser.add_argument("--road_surface",type=str, default="Wet")
    parser.add_argument("--vehicle",   type=str,   default="Truck - Motorcycle collision")
    parser.add_argument("--narrative", type=str,   default="Motorcycle collided with truck at high speed on wet highway")
    args = parser.parse_args()

    predict(
        hour=args.hour, weather=args.weather, lighting=args.lighting,
        junction=args.junction, traffic=args.traffic,
        victim=args.victim, age=args.age, lat=args.lat, lon=args.lon,
        road_class=args.road_class, road_surface=args.road_surface,
        vehicle=args.vehicle, narrative=args.narrative
    )
