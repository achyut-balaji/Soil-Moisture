# Soil Moisture Prediction Notebook

This project uses daily meteorological and soil observations from March 1 through September 6, 2010 to predict **10 cm soil moisture** (`cm3/cm3`). The complete workflow is in `Real_of_Good_Soil_Moisture_Final.ipynb`.

## What the notebook does

1. Loads meteorological and soil-moisture CSV files from GitHub.
2. Joins and validates the datasets by date.
3. Converts cumulative precipitation into daily precipitation.
4. Creates lag and rolling-weather features.
5. Splits the data chronologically to prevent future observations from leaking into training.
6. Compares eight classical machine-learning regressors, one logistic classifier, and two neural networks.
7. Reports regression metrics and compares actual versus predicted soil moisture over time.

## Data sources

- Meteorological data: `2010_Met_Data.csv`
- Soil moisture and temperature data: `2010_Soil_Moisture_And_Temp.csv`
- Source repository: <https://github.com/achyut-balaji/Soil-Moisture>

The final merged data contains 190 daily rows, 17 original columns, no duplicate dates, and no missing values. The date range is March 1 to September 6, 2010, with 189 one-day gaps and no larger gaps.

## Notebook code blocks

### 1. Library and data loading

The first block imports pandas, NumPy, plotting libraries, scikit-learn, and the `StandardScaler`. It reads both CSV files directly from GitHub and performs an inner, one-to-one merge on `Date`. It removes columns whose names begin with `Unnamed`, enables the Colab dataframe formatter, and displays the merged dataframe.

**Result:** `met_df`, `soil_df`, and `combined_df` are created; `combined_df` initially has 190 rows and 17 columns.

### 2. Dataset integrity checks

This block checks the merged dataframe shape, date range, duplicate dates, missing values, ordering, date frequency, and numeric ranges. It converts `Date` to a pandas datetime value.

**Result:** The data is complete, chronological, and already contains no duplicate dates.

### 3. Daily precipitation calculation

The data is sorted by date and reset to a clean row index. The cumulative precipitation column is differenced to produce `Daily Precipitation (mm)`.

The first precipitation value is `NaN` because there is no previous cumulative value. The first date is removed later during feature cleaning.

**Result:** `combined_df` gains one `Daily Precipitation (mm)` column. The notebook reports 1 missing value, a total of 80.77 mm for the differenced period, and 0 on the non-rainy daily readings.

### 4. Correlation heatmap

This block calculates numeric correlations and plots a seaborn heatmap using 10 x 8-inch dimensions. It is exploratory; the heatmap does not determine which features are automatically selected.

**Result:** A correlation matrix and heatmap are displayed.

### 5. Feature distributions

This block creates one histogram for every column using 20 bins and adjusts each plot's axis labels.

**Result:** A 20 x 10-inch distribution-grid figure shows each numeric feature's row-count distribution.

### 6. Feature engineering and train-test split

This block is the main preparation step:

- Removes whitespace from column names.
- Adds yesterday's and two-days-earlier 10 cm soil moisture:
  - `Soil_Moisture_lag_1d`
  - `Soil_Moisture_lag_2d`
- Adds precipitation and mean-temperature values lagged 1, 2, and 3 days.
- Adds a 7-day precipitation sum and 7-day mean-temperature average.
- Drops all rows containing NaNs created by differencing, shifting, or rolling.
- Removes `Date`, `DOY`, accumulated precipitation, and 10/20/40 cm moisture columns from the feature matrix.
- Sets 10 cm soil moisture as the continuous target.
- Uses an 80/20 chronological split with no shuffling.
- Standardizes features using training-data statistics only.
- Creates an empty results list and prediction dictionary.

The helper `evaluate_model()` calculates RMSE, MAE, and R2 and appends those values to `results`.

**Final prepared state:** After feature cleaning, the modeling dataframe has approximately 183 rows. The chronological split uses 146 rows for training and 37 rows for testing, with 22 input features. Scaling uses `X_train_scaled` and `X_test_scaled`.

### 7. Classical machine-learning models

This block trains and evaluates eight scikit-learn regressors:

- Linear Regression
- Ridge Regression
- Lasso Regression
- K-Nearest Neighbors
- Support Vector Regressor
- Random Forest
- Gradient Boosting
- Bayesian Ridge

Each model is trained on `X_train_scaled`, predicts `X_test_scaled`, and stores both predictions and metrics.

### 8. Binary soil-moisture classification

The continuous target is converted into two classes using the median of the training target:

- `0`: soil moisture at or below the training median
- `1`: soil moisture above the training median

Logistic regression predicts those classes and prints accuracy and precision/recall/F1 metrics.

**Saved execution result:** The threshold is `0.3763 cm3/cm3`, and the logistic classifier reaches `91.89%` accuracy on the 37 test rows.

### 9. Deep-learning models

This block sets a TensorFlow random seed and trains two neural networks.

#### MLP

- 64-unit dense layer with ReLU
- 20% dropout
- 32-unit dense layer with ReLU
- 1-unit output layer
- Adam optimizer
- MSE loss

#### 1D-CNN

- Conv1D with 32 filters and kernel size 3
- 2-point max pooling
- Flatten layer
- 32-unit dense layer
- 1-unit output layer

Both networks predict the daily change from yesterday's soil moisture, normalized by the training-change standard deviation. Their predictions are converted back to soil-moisture units and added to yesterday's value.

**Saved execution result:** MLP predictions range from `0.295499` to `0.444111`; actual test values range from `0.3043` to `0.4445`.

### 10. Persistence baseline and prediction table

This block adds a persistence baseline that predicts today's moisture as yesterday's 10 cm moisture.

It prints persistence classification accuracy and creates `all_predictions_df` with:

- Test date
- Actual 10 cm soil moisture
- One prediction column for every trained regression model
- One logistic-regression class column

The persistence baseline has `94.59%` binary classification accuracy using the median training threshold.

### 11. Ranked model comparison

This block de-duplicates the results, keeps the final metric row for each model, and sorts by RMSE ascending.

The actual executed metrics are:

| Rank | Model | RMSE | MAE | R2 |
|---:|---|---:|---:|---:|
| 1 | Ridge Regression | 0.015921 | 0.010863 | 0.902723 |
| 2 | Linear Regression | 0.016068 | 0.011117 | 0.900912 |
| 3 | Bayesian Ridge | 0.016143 | 0.010888 | 0.899990 |
| 4 | Lasso Regression | 0.016338 | 0.010246 | 0.897564 |
| 5 | Persistence (yesterday) | 0.017519 | 0.008876 | 0.882214 |
| 6 | MLP | 0.017730 | 0.008061 | 0.879366 |
| 7 | SVR | 0.020146 | 0.015987 | 0.844241 |
| 8 | Gradient Boosting | 0.020646 | 0.014770 | 0.836418 |
| 9 | Random Forest | 0.021287 | 0.016075 | 0.826103 |
| 10 | 1D-CNN | 0.022715 | 0.018548 | 0.801983 |
| 11 | KNN | 0.026217 | 0.020428 | 0.736219 |

In the saved results, Ridge Regression has the lowest RMSE and MLP has the lowest MAE. Ridge, Linear, Bayesian Ridge, and Lasso beat the persistence RMSE of `0.017519`.

### 12. Actual versus predicted plots

This block creates a 5 x 2 grid of line charts. It plots actual test values in black and each model's predictions as dashed blue lines. The test dates are taken from the chronological test split.

**Result:** Ten model-comparison plots are displayed.

## Final code state

After the notebook runs, the key variables are:

- `combined_df`: cleaned, ordered daily dataframe with `Daily Precipitation (mm)`
- `df_feat`: feature-engineering copy
- `df_clean`: complete rows with lag and rolling features
- `X`: feature matrix
- `y`: 10 cm soil-moisture target
- `X_train`, `X_test`, `y_train`, `y_test`: chronological split
- `X_train_scaled`, `X_test_scaled`: standardized feature matrices
- `ml_models`: eight fitted classical regression models
- `log_reg`: fitted binary logistic classifier
- `mlp`, `cnn`: fitted TensorFlow networks
- `predictions`: model names mapped to test-set predictions
- `results`: RMSE, MAE, and R2 for each model
- `all_predictions_df`: test dates, actual values, all regression predictions, and logistic classes
- `results_df`: unique results sorted from lowest to highest RMSE

## Accuracy conclusion

Ridge Regression is the best saved result by RMSE:

- RMSE: `0.015921`
- MAE: `0.010863`
- R2: `0.902723`

Linear Regression and Bayesian Ridge are close behind. The persistence baseline remains a strong and simple reference model. MLP has the lowest MAE in the saved table, but it does not beat Ridge or Linear Regression in RMSE.

## Limitations

- The test set is only 37 days, from August 1 through September 6, 2010.
- It contains a limited range of weather and soil-moisture patterns.
- Results use one chronological split rather than cross-validation.
- Neural networks use a fixed seed, but one run is not enough to quantify run-to-run uncertainty.
- The notebook is not a causal analysis; correlations and feature importance should not be interpreted as physical causation.
- The final markdown summary is present as code cell 12, but it is not the source of the metrics. The metrics above come from the executed `results_df` output.

## Running the notebook

The notebook is designed for Google Colab because it imports `google.colab.data_table`. It requires pandas, NumPy, matplotlib, seaborn, scikit-learn, and TensorFlow.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
```
