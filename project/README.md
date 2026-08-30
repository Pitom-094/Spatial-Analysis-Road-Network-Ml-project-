# Road Accident Risk Prediction – Research Pipeline
**Paper**: *Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction*  
**Department**: CSE, Shahjalal University of Science and Technology (SUST)  
**Authors**: Md. Farhan Hasin Anik (2022331024), Pitom Ghosh (2022331094)  
**Supervisor**: Dr.Shahidur Rahman

---

## Project Structure
```
project/
├── data/
│   └── ml_ready_accident_dataset.csv    ← Cleaned ML input (47,676 × 64)
├── src/
│   ├── config.py                         ← All hyperparameters & paths
│   ├── preprocessing.py                  ← Phase 3: Temporal split & scaler
│   ├── train.py                          ← Phases 5,6,8,9,14,15: Model training
│   ├── evaluate.py                       ← Phase 7: Metrics, plots, confusion matrix
│   └── explainability.py                 ← Phases 10,11,12: SHAP, GIS, GNN
├── models/
│   ├── best_model.pkl                    ← Best performing model
│   ├── preprocessor.pkl                  ← Fitted scaler
│   ├── feature_list.pkl                  ← Feature column list
│   ├── gnn_adjacency_matrix.npy          ← GCN/GraphSAGE adjacency
│   ├── gnn_node_features.npy             ← GNN node feature matrix
│   └── gnn_node_labels.npy              ← GNN node labels
├── results/
│   ├── figures/                          ← Publication-grade PNG figures (300 DPI)
│   └── tables/                           ← CSV/JSON/GeoJSON result tables
├── main.py                               ← Master pipeline orchestrator
├── predict.py                            ← Inference for new conditions
└── README.md
```

## Quick Start
```bash
# Run complete pipeline
python main.py

# Predict risk for a new scenario
python predict.py --hour 21 --weather Rainy --lighting Night --junction T-Junction
```

## Models Trained
| Model | Type | Phase |
|---|---|---|
| Logistic Regression | Baseline Statistical | Phase 5 |
| Decision Tree | Interpretable Baseline | Phase 5 |
| Random Forest | Ensemble Baseline | Phase 5 |
| XGBoost (tuned) | Advanced Gradient Boost | Phase 6 & 8 |
| LightGBM (tuned) | Advanced Gradient Boost | Phase 6 & 8 |

## Target Variable
`target_severity_label`: 0=Minor, 1=Serious, 2=Fatal (3-class)

## Temporal Split (Anti-Leakage)
- Train: 2007–2018 (~74.3%)
- Validation: 2019–2020 (~15.4%)  
- Test: 2021 (~10.3%)
