# Combined Soil Moisture Prediction Model

This project compares two approaches for predicting soil moisture at multiple depths (10 cm, 20 cm, and 40 cm) using daily meteorological and soil observations from March 1 through September 6, 2010. The complete workflow is in `Final_of_Combined_Soil_Moisture.ipynb`.

## Overview

The notebook implements two experimental approaches:

- **Experiment A (Original):** Train and evaluate separate, independent machine-learning models for each soil depth.
- **Experiment B (Pooled):** Combine observations from all three depths, include depth as a feature, and train a single unified model.

This allows direct comparison of depth-specific versus depth-agnostic prediction strategies.

## Data sources

- Meteorological data: `2010_Met_Data.csv`
- Soil moisture and temperature data: `2010_Soil_Moisture_And_Temp.csv`
- Source repository: <https://github.com/achyut-balaji/Soil-Moisture>

The dataset contains 190 daily observations spanning March 1 to September 6, 2010, with 17 original columns, no duplicate dates, and no missing values.

## Notebook workflow

### 1. Import libraries and load data

Imports analysis, machine-learning, deep-learning, and plotting libraries. Loads meteorological and soil-moisture CSV files directly from GitHub and merges them by date with validation.

**Result:** `combined_df` with 190 rows and 17 columns (March 1 through September 6, 2010).

### 2. Data validation and daily precipitation

Validates the merged dataset for missing values, duplicate dates, and required columns. Converts cumulative precipitation into daily totals using the diff() operation.

**Result:** `combined_df` gains `Daily Precipitation (mm)` column; total precipitation is 80.77 mm.

### 3. Defining the three soil-depth targets

Creates separate target variables for soil moisture at 10 cm, 20 cm, and 40 cm depths. These serve as the prediction targets for both experiments.

### 4. Model definitions

Defines a helper function `evaluate_model()` that computes RMSE, MAE, and R2 metrics. This function is used by all model comparisons.

### 5. Experiment A — Original depth-specific models

Runs three independent experiments, one for each depth. For each depth:

- **Feature engineering:** Removes column whitespace, adds lag features (1 and 2 days) and rolling features (7-day aggregates) for the target soil moisture.
- **Lag and rolling features:** Adds precipitation and temperature lags (1, 2, 3 days) and rolling means/sums.
- **Chronological train-test split:** 80% training, 20% testing (no shuffling).
- **Feature scaling:** Standardizes using training-set statistics only.
- **Model training:** Trains 11 models per depth:
  - **8 regressors:** Linear Regression, Ridge, Lasso, Bayesian Ridge, KNN, SVR, Random Forest, Gradient Boosting
  - **2 neural networks:** MLP (64→32 dense layers with dropout) and 1D-CNN (Conv1D + pooling + dense)
  - **1 baseline:** Persistence (yesterday's value)
  - **1 classifier:** Logistic regression (binary: dry/wet split at median)

**Results summary:**

| Depth | Best Model | RMSE | MAE | R2 |
|---|---|---:|---:|---:|
| 10 cm | 1D-CNN | 0.014775 | 0.007757 | 0.916226 |
| 20 cm | Linear Regression | 0.008352 | 0.005449 | 0.953187 |
| 40 cm | Random Forest | 0.010648 | 0.006105 | 0.887063 |

### 6. Experiment B — Pooled multi-depth model

Creates a unified dataset combining all three depths with depth as an additional feature. The workflow is similar to Experiment A but operates on the combined dataset:

- **Feature engineering:** Same lag and rolling features, plus the `Depth` categorical variable.
- **Chronological train-test split:** 80% training, 20% testing.
- **Model training:** Trains the same 11 models on the pooled data.
- **Classification:** Logistic regression on binary classes (median threshold).
- **Feature importance:** Random Forest feature importance is extracted and ranked.

**Best pooled result:**

| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| Ridge Regression | 0.011987 | 0.007255 | 0.919948 |

### 7. Output and exports

The notebook generates eight CSV files in the `output/` directory:

- `Original_Three_Depth_Results.csv` — Best model metrics for each depth-specific experiment.
- `Original_10_cm_Predictions.csv`, `Original_20_cm_Predictions.csv`, `Original_40_cm_Predictions.csv` — Predictions from each depth-specific model.
- `Pooled_Overall_Results.csv` — All pooled model metrics sorted by RMSE.
- `Pooled_Depth_Results.csv` — Pooled model performance broken down by depth.
- `Pooled_Feature_Importance.csv` — Random Forest feature importance from the pooled model.
- `Pooled_Predictions.csv` — Pooled model predictions on the test set.

## Key findings

### Experiment A (Original — depth-specific models)

- **10 cm depth:** 1D-CNN achieves the best RMSE (0.014775) and highest R2 (0.916226), indicating that neural networks capture depth-specific dynamics.
- **20 cm depth:** Linear Regression achieves the best RMSE (0.008352) and highest R2 (0.953187), suggesting simpler linear relationships work well at this depth.
- **40 cm depth:** Random Forest achieves the best RMSE (0.010648) with R2 of 0.887063, indicating non-linear patterns.

### Experiment B (Pooled — unified model across depths)

- **Ridge Regression** achieves the best overall RMSE (0.011987) and R2 (0.919948) when trained on pooled data with depth as a feature.
- This suggests that a regularized linear model can effectively unify predictions across all three depths while accounting for depth-specific bias.

### Comparison

- Depth-specific models generally achieve lower RMSE at their target depths than the pooled model.
- However, the pooled model offers a unified interface and may generalize better if applied to new depths.
- Ridge Regression is robust across both approaches.

## Limitations

- The test set spans only August 1 through September 6, 2010 (approximately 37 days), which may not capture full seasonal variability.
- One chronological train-test split is used rather than cross-validation, limiting uncertainty quantification.
- Neural networks use a fixed random seed; multiple runs would better characterize performance variability.
- Feature importance is only computed for the Random Forest model in the pooled approach.
## Running the notebook

The notebook is designed for Google Colab and can also be run locally. It requires the following dependencies:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, BayesianRidge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
```

**Recommended execution environment:**
- **Google Colab** (easiest; free GPU access)
- Python 3.8 or later
- TensorFlow 2.10+
- scikit-learn 1.0+

**To run locally:**
```bash
pip install pandas numpy matplotlib tensorflow scikit-learn
python -m jupyter notebook Final_of_Combined_Soil_Moisture.ipynb
```

**Expected output:**
The notebook generates a summary table comparing all models and exports results to CSV files in the `output/` directory.

## Project structure

```
├── README.md                                    # This file
├── Final_of_Combined_Soil_Moisture.ipynb       # Latest combined model notebook
├── data/
│   ├── 2010_Met_Data.csv                       # Meteorological observations
│   └── 2010_Soil_Moisture_And_Temp.csv         # Soil moisture and temperature
├── output/                                      # Generated CSV results
│   ├── Original_Three_Depth_Results.csv
│   ├── Original_10_cm_Predictions.csv
│   ├── Original_20_cm_Predictions.csv
│   ├── Original_40_cm_Predictions.csv
│   ├── Pooled_Overall_Results.csv
│   ├── Pooled_Depth_Results.csv
│   ├── Pooled_Feature_Importance.csv
│   └── Pooled_Predictions.csv
└── [Legacy notebooks]                          # Earlier single-depth experiments
    ├── 10_cm_of_Soil_Moisture_Final.ipynb
    ├── 20_cm_of_Soil_Moisture_Final.ipynb
    └── 40_cm_of_Soil_Moisture_Final.ipynb
```
