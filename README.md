# Freight Rate Prediction Challenge

A machine learning solution for predicting freight shipment rates using historical shipment information, engineered features, and chronological model validation.

The original assessment instructions and datasets are supplied separately and are not included in this repository.

## 1. Project Objective

The objective is to build a regression model that predicts freight rates (`posted_rate`) using shipment-related information such as:

- Pickup and delivery locations
- Shipment distance
- Equipment type
- Shipment weight
- Date-related features
- Available market signals

The solution generates predictions for the supplied validation dataset and December 2025 forecasting inputs.

## 2. Dataset Description

| Dataset | Records | Purpose |
|---|---:|---|
| `data/train-test.csv` | 48,000 | Model training and development |
| `data/validation.csv` | 12,000 | Validation predictions |
| `data/validation-predictions-template.csv` | 12,000 | Required prediction template |
| `data/december-chart-inputs.csv` | 31 | December 2025 predictions |

The target variable in the training dataset is `posted_rate`.

## 3. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- ReportLab

## 4. Data Preprocessing

The preprocessing pipeline includes:

- Median imputation for numerical features.
- Most-frequent-value imputation for categorical features.
- Missing-value indicators.
- One-hot encoding of categorical variables.
- Handling of unseen categories during prediction.

Identifiers and target-related columns are excluded from model inputs to prevent target leakage.

## 5. Feature Engineering

The following features were engineered:

- Month, day of year, and day of week.
- Cyclic month encoding using sine and cosine.
- Absolute shipment weight.
- Negative-weight indicator.
- Missing-weight indicator.
- Missing-market-index indicator.
- Missing-quote-signal indicator.
- Pickup and delivery coordinate differences.
- Haversine geographic distance.

## 6. Validation Strategy

Chronological validation was used to simulate predicting future freight rates using historical data.

| Fold | Training Period | Evaluation Period |
|---|---|---|
| Fold 1 | January–June 2025 | July–August 2025 |
| Fold 2 | January–August 2025 | September–October 2025 |

This approach avoids randomly mixing earlier and later observations.

### Model Comparison

Average results across the two chronological validation folds:

| Model | Average RMSE | Average MAE | Average R² |
|---|---:|---:|---:|
| Tuned HistGradientBoosting | $630.72 | $124.46 | 0.8251 |
| Extra Trees | $686.24 | $174.20 | 0.7929 |
| Random Forest | $707.79 | $223.23 | 0.7780 |

The tuned HistGradientBoosting model achieved the best average performance among the evaluated configurations.

These results represent development cross-validation performance, not the final hidden validation metrics.

## 7. Final Model

The selected estimator is `HistGradientBoostingRegressor`.

| Parameter | Value |
|---|---|
| Loss | absolute_error |
| max_leaf_nodes | 15 |
| learning_rate | 0.05 |
| max_iter | 300 |
| l2_regularization | 1.0 |
| random_state | 42 |

The final pipeline is trained on all 48,000 labeled training records.

The trained model is saved as `final_model.joblib`.

## 8. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Spotter-ML-Assessment
```

Create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Dataset Setup

Create a `data` directory and place the assessment-provided files inside it:

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

These files are excluded from this public repository.


## 9. Run the Project

### Step 1: Generate predictions

```bash
python src/train_final.py
```

This generates:

- `final_model.joblib`
- `validation_predictions.csv`
- Updated `data/december-chart-inputs.csv`

### Step 2: Run the official scorer

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

The scorer validates both prediction files and generates:

`scorer_results/candidate_december.png`

### Step 3: Generate the technical report

```bash
python src/create_report.py
```

The report is saved to:

`reports/Spotter_ML_Assessment_Report.pdf`

**Note:** The training script writes December predictions into the original December input file. Keep an untouched copy of the original input if you need to rerun the pipeline.

## 10. Generated Deliverables

| File | Description |
|---|---|
| `validation_predictions.csv` | Predictions for 12,000 validation records |
| `data/december-chart-inputs.csv` | December inputs with predicted rates |
| `final_model.joblib` | Trained machine learning pipeline |
| `scorer_results/candidate_december.png` | December prediction chart |
| `reports/Spotter_ML_Assessment_Report.pdf` | Technical assessment report |

## 11. Official Scorer Verification

The official scorer successfully reported:

- 12,000 final validation predictions validated.
- 31 fixed December predictions validated.
- December chart generated successfully.

The scorer checks prediction structure and completeness. Final hidden validation metrics are calculated by Spotter after submission.

## 12. Limitations

The December input dataset does not include market-index values, quote signals, or geographic coordinates. Therefore, these features are unavailable for December predictions and are handled by the preprocessing pipeline.

The near-constant December predictions should be interpreted in light of these missing inputs.

## 13. Conclusion

A complete freight-rate prediction pipeline was developed using Python and Scikit-learn.

The solution includes data preprocessing, feature engineering, chronological validation, model comparison, final model training, prediction generation, and official scorer verification.

The tuned HistGradientBoosting model achieved the best average performance among the evaluated development configurations.

## Author

**Harshitha Selvaraj**

Machine Learning Engineer Assessment Project

Focus: Machine Learning | Python | Predictive Analytics | Feature Engineering