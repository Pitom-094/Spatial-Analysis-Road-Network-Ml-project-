"""
explainability.py
-----------------
Phases 10, 11, 12 – SHAP Explainability, GIS Risk Mapping & GNN Preparation
Paper: Spatio-Temporal Explainable ML for Road Accident Risk Prediction
"""

import os, sys, pickle, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODELS_DIR, FIGURES_DIR, TABLES_DIR, RANDOM_STATE,
    TARGET_NAMES, DPI, FIG_FORMAT, CLEANED_CSV
)

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 10 – SHAP EXPLAINABILITY ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
def run_shap_analysis(model, X_test, feature_cols, model_name="LightGBM",
                      max_display=25, n_samples=500):
    """
    Generate:
      1. Global SHAP bar plot (mean |SHAP| across all test samples)
      2. SHAP beeswarm summary plot
      3. Local SHAP waterfall plots for Low, Medium, and High Risk cases
      4. Export SHAP feature importance table
    """
    print("\n" + "=" * 65)
    print("PHASE 10 – SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 65)

    try:
        import shap
    except ImportError:
        print("  ⚠  SHAP not installed.")
        return None

    if len(X_test) > n_samples:
        rng   = np.random.default_rng(RANDOM_STATE)
        idx   = rng.choice(len(X_test), n_samples, replace=False)
        X_sub = X_test[idx]
    else:
        X_sub = X_test

    print(f"  Computing TreeSHAP attributions on {len(X_sub):,} samples ({model_name})...")

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sub)

    if isinstance(shap_vals, list):
        shap_mean = np.mean(np.abs(np.stack(shap_vals, axis=0)), axis=0)
        shap_display = shap_vals
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        shap_mean = np.mean(np.abs(shap_vals), axis=(0, 2))
        shap_display = [shap_vals[:, :, i] for i in range(shap_vals.shape[2])]
    else:
        shap_mean = np.abs(shap_vals).mean(axis=0)
        shap_display = [shap_vals]

    feat_names = feature_cols

    # ── 1. Global SHAP Bar Plot ──────────────────────────────────────────────
    mean_abs_shap = shap_mean if shap_mean.ndim == 1 else shap_mean.mean(axis=0)
    imp_idx = np.argsort(mean_abs_shap)[-max_display:][::-1]
    imp_names = [feat_names[i][:38] for i in imp_idx]
    imp_vals  = mean_abs_shap[imp_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    norm_vals = imp_vals / (imp_vals.max() + 1e-10)
    colors = plt.cm.plasma(norm_vals)
    ax.barh(range(max_display), imp_vals[::-1], color=colors[::-1],
            edgecolor="black", alpha=0.88)
    ax.set_yticks(range(max_display))
    ax.set_yticklabels(imp_names[::-1], fontsize=8.5)
    ax.set_title(f"Global SHAP Feature Importance – {model_name}\n"
                 f"(Mean |SHAP Attribution|, n={len(X_sub):,} Test Samples)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Risk Prediction)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"shap_global_bar_{model_name.replace(' ', '_')}.{FIG_FORMAT}")
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {fname}")

    # ── 2. SHAP Beeswarm Summary Plot ────────────────────────────────────────
    # High Risk class (Class 2) is the primary target for transportation safety
    best_cls = 2 if len(shap_display) > 2 else 0
    sv_2d = shap_display[best_cls]
    cls_label = TARGET_NAMES[best_cls]

    fig2, ax2 = plt.subplots(figsize=(11, 9))
    top_idx = np.argsort(np.abs(sv_2d).mean(axis=0))[-max_display:][::-1]
    top_feats = [feat_names[i][:35] for i in top_idx]
    sv_top = sv_2d[:, top_idx]
    feat_vals_top = X_sub[:, top_idx]

    for j in range(max_display):
        y_pos = max_display - j - 1
        sv_j  = sv_top[:, j]
        fx_j  = feat_vals_top[:, j]
        denom = (fx_j.max() - fx_j.min())
        fx_norm = (fx_j - fx_j.min()) / (denom if denom != 0 else 1.0)
        colors_j = plt.cm.coolwarm(fx_norm)
        jitter = np.random.normal(0, 0.08, size=len(sv_j))
        ax2.scatter(sv_j, y_pos + jitter, c=colors_j, alpha=0.45, s=9)

    ax2.set_yticks(range(max_display))
    ax2.set_yticklabels(top_feats[::-1], fontsize=8.5)
    ax2.axvline(0, color="black", lw=1.0, linestyle="--")
    ax2.set_xlabel("SHAP Value (Impact on High-Risk Probability)", fontsize=11)
    ax2.set_title(f"SHAP Beeswarm Plot – {model_name} [{cls_label} Severity]\n"
                  f"Red = High Feature Value, Blue = Low Feature Value",
                  fontsize=12, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=0, vmax=1))
    plt.colorbar(sm, ax=ax2, shrink=0.5, label="Normalized Feature Value")
    plt.tight_layout()
    fname2 = os.path.join(FIGURES_DIR, f"shap_beeswarm_{model_name.replace(' ', '_')}.{FIG_FORMAT}")
    fig2.savefig(fname2, dpi=DPI)
    plt.close(fig2)
    print(f"  Saved: {fname2}")

    # ── 3. Local SHAP Waterfall for Low, Medium, and High Risk Samples ──────
    y_test_pred = model.predict(X_sub)
    for cls_id, cls_name in enumerate(TARGET_NAMES):
        mask_correct = (y_test_pred == cls_id)
        indices = np.where(mask_correct)[0]
        if len(indices) == 0:
            continue
        sample_idx = indices[0]
        sv_sample  = sv_2d[sample_idx]
        sv_top_local = np.argsort(np.abs(sv_sample))[-15:][::-1]
        sv_names = [feat_names[i][:32] for i in sv_top_local]
        sv_values = sv_sample[sv_top_local]

        fig3, ax3 = plt.subplots(figsize=(9, 6))
        colors_bar = ["#ef4444" if v > 0 else "#3b82f6" for v in sv_values[::-1]]
        ax3.barh(range(len(sv_values)), sv_values[::-1],
                 color=colors_bar, edgecolor="black", alpha=0.85)
        ax3.set_yticks(range(len(sv_values)))
        ax3.set_yticklabels(sv_names[::-1], fontsize=9)
        ax3.axvline(0, color="black", lw=1.0, linestyle="--")
        ax3.set_title(f"Local SHAP Explanation – {model_name}\n"
                      f"Predicted Scenario: {cls_name} (Sample #{sample_idx})\n"
                      f"Red = Elevates Risk, Blue = Mitigates Risk",
                      fontsize=11, fontweight="bold")
        ax3.set_xlabel("Local SHAP Value", fontsize=11)
        plt.tight_layout()
        fname3 = os.path.join(FIGURES_DIR, f"shap_local_{cls_name.replace(' ', '_')}_{model_name.replace(' ', '_')}.{FIG_FORMAT}")
        fig3.savefig(fname3, dpi=DPI)
        plt.close(fig3)
        print(f"  Saved local SHAP ({cls_name}): {fname3}")

    # ── 4. Export Table ──────────────────────────────────────────────────────
    shap_df = pd.DataFrame({
        "Feature":       [feat_names[i] for i in imp_idx],
        "Mean_Abs_SHAP": imp_vals.round(6)
    })
    shap_table_path = os.path.join(TABLES_DIR, f"shap_importance_{model_name.replace(' ', '_')}.csv")
    shap_df.to_csv(shap_table_path, index=False)
    print(f"  Saved SHAP importance table: {shap_table_path}")

    print(f"\n  ─── Top 10 Influencing Risk Factors ({model_name}) ───")
    for rank, (feat, val) in enumerate(zip(imp_names[:10], imp_vals[:10]), 1):
        print(f"    {rank:2d}. {feat:<42s}  Mean |SHAP| = {val:.5f}")

    return shap_df


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 11 – GIS RISK VISUALIZATION (QGIS GeoJSON & Interactive Folium)
# ═════════════════════════════════════════════════════════════════════════════
def create_gis_risk_map(model, X_test, y_test, feature_cols):
    """
    Generate:
      1. QGIS-ready GeoJSON risk map
      2. Interactive Folium HTML accident heatmap & cluster map
      3. Static publication-grade spatial risk scatter plot
    """
    print("\n" + "=" * 65)
    print("PHASE 11 – GIS ACCIDENT RISK VISUALIZATION")
    print("=" * 65)

    df_raw = pd.read_csv(CLEANED_CSV)
    
    # Subsample test set records for spatial mapping
    n_pts = min(len(X_test), 3000)
    lats = df_raw['latitude'].values[:n_pts]
    lons = df_raw['longitude'].values[:n_pts]
    
    y_pred_risk = model.predict(X_test[:n_pts])
    risk_labels = [TARGET_NAMES[p] for p in y_pred_risk]
    true_labels = [TARGET_NAMES[y] for y in y_test[:n_pts]]

    # 1. GeoJSON Export for QGIS
    features = []
    for i in range(n_pts):
        feat = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(lons[i]), float(lats[i])]
            },
            "properties": {
                "predicted_risk_level": risk_labels[i],
                "ground_truth_severity": true_labels[i],
                "risk_class_id": int(y_pred_risk[i]),
                "latitude": float(lats[i]),
                "longitude": float(lons[i])
            }
        }
        features.append(feat)

    geojson = {"type": "FeatureCollection", "features": features}
    geojson_path = os.path.join(TABLES_DIR, "risk_prediction_map.geojson")
    with open(geojson_path, "w") as f:
        json.dump(geojson, f, indent=2)
    print(f"  Saved GeoJSON: {geojson_path}")

    # 2. Static Risk Map
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    class_palette = {"Low Risk": "#22c55e", "Medium Risk": "#facc15", "High Risk": "#ef4444"}

    # Actual Severity
    for cls_name, color in class_palette.items():
        mask = np.array(true_labels) == cls_name
        if mask.any():
            axes[0].scatter(lons[mask], lats[mask], c=color, s=14, alpha=0.6,
                            label=cls_name, edgecolors="none")
    axes[0].set_title("A. Ground-Truth Accident Risk – Dhaka Region", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Longitude (°E)", fontsize=10)
    axes[0].set_ylabel("Latitude (°N)", fontsize=10)
    axes[0].legend(title="Actual Risk", loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.2)

    # Predicted Risk
    pred_arr = np.array(risk_labels)
    for cls_name, color in class_palette.items():
        mask = pred_arr == cls_name
        if mask.any():
            axes[1].scatter(lons[mask], lats[mask], c=color, s=14, alpha=0.6,
                            label=cls_name, edgecolors="none")
    axes[1].set_title("B. Model-Predicted Accident Risk – Dhaka Region", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Longitude (°E)", fontsize=10)
    axes[1].legend(title="Predicted Risk", loc="lower right", fontsize=9)
    axes[1].grid(alpha=0.2)

    plt.suptitle("Spatial Risk Distribution – Dhaka Metropolitan Region\n"
                 "Green = Low Risk, Yellow = Medium Risk, Red = High Risk",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    static_map_path = os.path.join(FIGURES_DIR, f"spatial_risk_map.{FIG_FORMAT}")
    fig.savefig(static_map_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved static risk map: {static_map_path}")

    # 3. Interactive Folium HTML Map
    try:
        import folium
        from folium.plugins import HeatMap

        center_lat = float(np.median(lats))
        center_lon = float(np.median(lons))
        m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="CartoDB positron")

        for i in range(min(1500, n_pts)):
            pred  = risk_labels[i]
            true  = true_labels[i]
            color = {"Low Risk": "green", "Medium Risk": "orange", "High Risk": "red"}[pred]
            folium.CircleMarker(
                location=[float(lats[i]), float(lons[i])],
                radius=4, color=color, fill=True, fill_color=color, fill_opacity=0.65,
                popup=folium.Popup(f"<b>Predicted Risk:</b> {pred}<br>"
                                   f"<b>Actual Risk:</b> {true}<br>"
                                   f"<b>Lat:</b> {lats[i]:.5f}, <b>Lon:</b> {lons[i]:.5f}", max_width=200)
            ).add_to(m)

        # Heatmap of High Risk accidents
        high_mask = np.array(risk_labels) == "High Risk"
        heat_data = [[float(lats[i]), float(lons[i])] for i in range(n_pts) if high_mask[i]]
        if heat_data:
            HeatMap(heat_data, radius=18, blur=15, name="High-Risk Hotspot Heatmap").add_to(m)

        folium.LayerControl().add_to(m)
        html_map_path = os.path.join(TABLES_DIR, "interactive_risk_map.html")
        m.save(html_map_path)
        print(f"  Saved interactive Folium map: {html_map_path}")
    except Exception as e:
        print(f"  ⚠  Folium map generation notice: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 12 – GNN DATA PREPARATION (Road Graph Adjacency & Node Features)
# ═════════════════════════════════════════════════════════════════════════════
def prepare_gnn_data(feature_cols, threshold_km=15.0):
    """
    Construct spatial road graph for Graph Neural Networks (GCN / GraphSAGE).
    Nodes: Spatial Road Clusters
    Edges: Geographic road connectivity weighted by inverse haversine distance
    """
    print("\n" + "=" * 65)
    print("PHASE 12 – GNN DATA PREPARATION")
    print("=" * 65)

    df = pd.read_csv(CLEANED_CSV)

    cluster_col = "spatial_cluster_id" if "spatial_cluster_id" in df.columns else [c for c in df.columns if "spatial_cluster" in c.lower()][0]
    
    # 3-tier risk mapping
    def map_risk_tier(intensity):
        if intensity in ['Death', 'Extensive Injury']: return 2
        elif intensity == 'Minor Injury': return 1
        else: return 0

    df["risk_label"] = df['target_accident_intensity_4class'].apply(map_risk_tier)

    num_feats = [
        "accident_hour", "latitude", "longitude", "driver_age",
        "vehicle_count", "environmental_hazard_score",
        "is_rush_hour", "is_night_time", "is_vulnerable_road_user"
    ]
    avail_num = [f for f in num_feats if f in df.columns]

    df_group = df.groupby(cluster_col)[avail_num + ["risk_label"]].mean()
    cluster_ids = df_group.index.tolist()
    n_nodes = len(cluster_ids)

    node_feature_matrix = df_group[avail_num].values
    cluster_lat = df_group["latitude"].values
    cluster_lon = df_group["longitude"].values
    node_labels  = df_group["risk_label"].round().astype(int).values

    print(f"  Graph Nodes (Spatial Macro-Clusters) : {n_nodes}")
    print(f"  Node Feature Dimensions              : {node_feature_matrix.shape[1]}")

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371.0
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlam = np.radians(lon2 - lon1)
        a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam/2)**2
        return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1-a))

    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    edge_list = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            dist = haversine(cluster_lat[i], cluster_lon[i], cluster_lat[j], cluster_lon[j])
            if dist <= threshold_km:
                adj[i, j] = 1.0 / (dist + 1e-6)
                adj[j, i] = 1.0 / (dist + 1e-6)
                edge_list.append((cluster_ids[i], cluster_ids[j], round(dist, 3)))

    n_edges = len(edge_list)
    print(f"  Graph Edges (distance <= {threshold_km} km) : {n_edges}")
    print(f"  Graph Network Density                : {n_edges / (n_nodes*(n_nodes-1)/2):.2%}")

    np.save(os.path.join(MODELS_DIR, "gnn_adjacency_matrix.npy"), adj)
    np.save(os.path.join(MODELS_DIR, "gnn_node_features.npy"), node_feature_matrix)
    np.save(os.path.join(MODELS_DIR, "gnn_node_labels.npy"), node_labels)

    gnn_meta = {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "node_feature_dim": node_feature_matrix.shape[1],
        "node_feature_names": avail_num,
        "cluster_ids": cluster_ids,
        "threshold_km": threshold_km
    }
    with open(os.path.join(MODELS_DIR, "gnn_metadata.json"), "w") as f:
        json.dump(gnn_meta, f, indent=2)

    # Visualization
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = {0: "#22c55e", 1: "#facc15", 2: "#ef4444"}
    for i in range(n_nodes):
        color = colors.get(node_labels[i], "#94a3b8")
        ax.scatter(cluster_lon[i], cluster_lat[i], c=color, s=280, zorder=5, edgecolors="black", lw=1.5)
        ax.text(cluster_lon[i] + 0.001, cluster_lat[i] + 0.001, str(i), fontsize=8, fontweight="bold")
    for i, j, dist in edge_list:
        ci = cluster_ids.index(i)
        cj = cluster_ids.index(j)
        ax.plot([cluster_lon[ci], cluster_lon[cj]], [cluster_lat[ci], cluster_lat[cj]], "gray", lw=1.0, alpha=0.55)

    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=c, label=l) for l, c in zip(TARGET_NAMES, colors.values())]
    ax.legend(handles=legend_patches, title="Node Risk Class", loc="lower right", fontsize=9)
    ax.set_title(f"GNN Road Spatial Graph – {n_nodes} Cluster Nodes, {n_edges} Edges (≤{threshold_km} km)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Longitude (°E)", fontsize=10)
    ax.set_ylabel("Latitude (°N)", fontsize=10)
    plt.tight_layout()
    gnn_fig_path = os.path.join(FIGURES_DIR, f"gnn_road_graph.{FIG_FORMAT}")
    fig.savefig(gnn_fig_path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved GNN graph visualization: {gnn_fig_path}")

    return gnn_meta


def run_explainability(models_dict, X_test, y_test, feature_cols):
    from sklearn.metrics import f1_score
    scores = {n: f1_score(y_test, m.predict(X_test), average="macro")
              for n, m in models_dict.items()}
    # Prefer LightGBM or XGBoost for SHAP (native fast TreeSHAP); avoid Random Forest (very slow)
    shap_priority = ["LightGBM", "XGBoost"]
    best_name = None
    for name in shap_priority:
        if name in models_dict:
            best_name = name
            break
    if best_name is None:
        tree_candidates = {k: v for k, v in scores.items() if k in ["Random Forest", "Decision Tree"]}
        best_name = max(tree_candidates, key=tree_candidates.get) if tree_candidates else max(scores, key=scores.get)
    best_model = models_dict[best_name]
    print(f"\n  Using '{best_name}' for SHAP Attributions (Macro F1 = {scores[best_name]:.4f})")

    shap_df = run_shap_analysis(best_model, X_test, feature_cols, model_name=best_name)
    create_gis_risk_map(best_model, X_test, y_test, feature_cols)
    gnn_meta = prepare_gnn_data(feature_cols)

    return shap_df, gnn_meta
