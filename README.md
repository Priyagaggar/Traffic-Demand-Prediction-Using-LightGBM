# 🚗 Traffic Demand Prediction Using LightGBM

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-green.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end high-performance machine learning repository for predicting urban traffic demand. This project implements advanced spatial-temporal feature engineering, fold-aware leak-proof target encoding, and a robust 5-Fold LightGBM Regressor ensemble to achieve an out-of-fold (OOF) R² score of **95.90%**.

---

## 📍 Project Workflow Pipeline

The pipeline follows a systematic workflow to ingest data, clean features, construct spatial-temporal interactions, model the demand using gradient boosted decision trees, and export submission-ready predictions.

![ML Pipeline Workflow](images/workflow.png)

---

## 📂 Repository Structure

The project directory is structured as follows:

```text
Traffic-Demand-Prediction-Using-LightGBM/
│
├── README.md                              # Comprehensive project documentation
├── Traffic_Demand_Prediction.ipynb        # Main Jupyter Notebook with code & cells
├── requirements.txt                       # Package dependencies
│
├── data/                                  # Raw dataset directory
│   ├── train.csv                          # Historical training demand data
│   └── test.csv                           # Evaluation test data
│
├── outputs/                               # Model output predictions
│   └── traffic_demand_predictions.csv     # Final ensembled predictions
│
└── images/                                # Project visualizations
    ├── workflow.png                       # Pipeline workflow diagram
    ├── feature_importance.png             # LightGBM feature gain importances
    └── model_performance.png              # Actual vs. Predicted OOF demand validation
```

---

## 🛠️ Feature Engineering & Spatial-Temporal Processing

To capture complex multi-resolution urban mobility patterns, we engineered 46 features, grouped into three primary categories:

### 1. Temporal & Cyclical Features
- **Cyclical Encoding**: Raw hours, minutes, and day numbers are converted to radial coordinates using sine and cosine transformations (`hour_sin`, `hour_cos`, etc.) to preserve the temporal continuity (e.g., hour 23 is close to hour 0).
- **Traffic Context**: Categorized time blocks (e.g. rush hours, night times, and weekends) were generated to model traffic surges during peak commute periods.

### 2. Multi-Resolution Geohash Prefixing
Geohash strings represent spatial coordinates. We prefix-sliced geohashes at levels 3, 4, 5, and 6:
- `geo_3` (broad regional view, ~150km × 150km)
- `geo_4` (~39km × 19km)
- `geo_5` (~4.9km × 4.9km)
- `geo_6` (micro-locality view, ~1.2km × 0.6km)

### 3. Leak-Free Fold-Aware Target Encoding
Target encoding category columns (like spatial geohashes) using target demand can introduce massive data leakage. To prevent this, we calculate target statistics (`mean`, `std`, `median`) out-of-fold (OOF):
- For training folds, statistics are calculated strictly using the complementary training splits.
- Unseen categories or missing validation points are filled with global means.

### 4. Cross-Group Interactions
- **Spatio-Temporal Means**: `geo5_hour_mean` and `geo5_day_mean` model the historical average demand at specific locations during specific hours/days of the week.
- **Micro-Environment**: Combines number of lanes, landmarks, and temperature buckets.

---

## 🤖 Model & Hyperparameters

We utilize a **LightGBM Regressor** trained within a **5-Fold Cross Validation** scheme. 

### Selected Hyperparameters
```python
params = {
    'objective':         'regression',
    'metric':            'rmse',
    'learning_rate':     0.02,
    'num_leaves':        255,          # Large capacity to capture deep interactions
    'feature_fraction':  0.7,          # Feature subsampling for generalization
    'bagging_fraction':  0.8,          # Data bagging to prevent overfitting
    'bagging_freq':      5,
    'min_child_samples': 20,
    'reg_alpha':         0.05,
    'reg_lambda':        0.1,
    'verbosity':         -1,
    'random_state':      42,
}
```

---

## 📊 Evaluation & Performance

The ensemble model achieves extremely high predictive accuracy, yielding stable performance across all folds.

### Out-of-Fold Cross-Validation Scores
- **Fold 1 R²**: 95.96% (best iter = 1870)
- **Fold 2 R²**: 95.82% (best iter = 2420)
- **Fold 3 R²**: 96.09% (best iter = 1571)
- **Fold 4 R²**: 95.46% (best iter = 1539)
- **Fold 5 R²**: 96.16% (best iter = 1825)
- **Overall OOF R² Score**: **95.90%**

### Model Diagnostics & Output Visualizations

| Actual vs. Predicted Demand Distribution | Feature Importance (Gain) |
|:---:|:---:|
| ![Model Performance](images/model_performance.png) | ![Feature Importance](images/feature_importance.png) |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Pip package manager

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Traffic-Demand-Prediction-Using-LightGBM.git
   cd Traffic-Demand-Prediction-Using-LightGBM
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Execution
You can run the notebook directly in your Jupyter environment:
```bash
jupyter notebook Traffic_Demand_Prediction.ipynb
```
Or execute the pipeline directly in the console:
```bash
python scratch/extracted_code.py
```
Upon execution, predictions will be written to `outputs/traffic_demand_predictions.csv`.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
