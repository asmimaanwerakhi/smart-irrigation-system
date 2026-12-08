# Smart Irrigation System Using Machine Learning

**IoT 429 - Machine Learning for IoT**

An academically honest, reproducible smart-irrigation coursework project that profiles a supplied Excel workbook, compares a majority-class baseline with a shallow decision-tree classifier, evaluates the model on a later chronological holdout, saves plots and predictions, and provides a Streamlit dashboard for the saved results.

> [!IMPORTANT]
> The `Best Time` target is a **collection-time schedule-window label**. It is not a measured plant-water-need label, irrigation-effectiveness result, or pump-status prediction. The supplied workbook is explicitly described as semi-synthetic.

## Project Status

### Implemented

- Excel dataset loading and profiling
- Missing-value and documented sensor fault-code handling
- Leakage-aware median imputation inside a scikit-learn pipeline
- Chronological 80:20 train/test split
- Majority-class baseline
- Decision Tree Classifier
- Saved evaluation metrics and per-row predictions
- Ten generated Matplotlib/Seaborn figures
- Saved-model reload verification
- Interactive Streamlit dashboard for existing artifacts
- Jupyter notebook that runs the same workflow

### Not Implemented

- Physical irrigation hardware
- Live sensor integration
- Pump or relay control
- Safety interlocks
- Cloud deployment
- Real-time prediction service
- Validated agronomic decision-making

The Streamlit application is a **saved-results dashboard**, not a live control or inference system.

## Critical Academic Interpretation

The workbook's `Notes` sheet defines the target exactly as follows:

- **Class 0:** `10:00-15:59`; documented as irrigation halted/the worst time because temperatures are highest.
- **Class 1:** `20:00-04:59` and the two allowed schedule periods `05:00-09:59` and `16:00-19:59`.

Class 1 is therefore not a pure "best-time" class. It combines the stated best window with allowed periods that the notes say are not necessarily the best time to water.

The label matches the timestamp rule in all 139,680 rows. The model does not receive `Timestamp`, but it may still learn indirect time-of-day associations through sensors such as LDR. This is not evidence of plant-water need or causal irrigation value.

## Dataset

| Item | Exact value |
|---|---|
| File | `dataset/dataset.xlsx` |
| Format | Excel workbook (`.xlsx`) |
| Sheets | `Data`, `Notes` |
| Data shape | 139,680 rows × 11 columns |
| Timestamp range | 2026-05-12 00:00:00 to 2026-08-16 23:59:00 |
| Cadence | One minute |
| Duplicate rows | 0 |
| Duplicate timestamps | 0 |

The `Data` sheet contains:

`Timestamp`, `Soil Moisture 1`, `Soil Moisture 2`, `Soil Temp1`, `Soil Temp2`, `Env Temp`, `Humidity`, `LDR`, `Keladi`, `Jasmine`, and `Best Time`.

The `Notes` sheet documents dataset construction, sensor quality, target meanings, event thresholds, and a 97-day source/environment mapping. It describes the workbook as semi-synthetic:

- Environmental columns are based on real logs.
- Soil-moisture readings are simulated.
- Irrigation event targets are simulated.
- Noise, missing values, sensor outliers, and label flips were deliberately added.
- 88 indoor days and 9 outdoor days were retained and placed back-to-back in a continuous date range.

The clean version mentioned by the workbook, `irrigation_continuous_corrected_v5.xlsx`, is not present in this repository.

### Dataset Profile

- The detailed machine-readable profile is available at [`outputs/evaluation/dataset_profile.json`](outputs/evaluation/dataset_profile.json).
- The human-readable profile is available at [`outputs/evaluation/dataset_profile.md`](outputs/evaluation/dataset_profile.md).

## Target and Class Distribution

| Target value | Meaning | Full-dataset count |
|---|---|---:|
| 0 | 10:00-15:59 irrigation pause | 34,920 |
| 1 | Other schedule windows | 104,760 |

The chronological holdout contains:

| Holdout class | Count |
|---|---:|
| 0 | 6,936 |
| 1 | 21,000 |

Target generation was not performed by this project. The workbook generated/assigned `Best Time` by collection hour, and the implementation verifies that 139,680 of 139,680 labels match the documented rule.

`Keladi` and `Jasmine` are documented as separate irrigation-event indicators:

- `1` = irrigation event in progress
- `0` = no irrigation event

They are not used as model inputs or as targets in this experiment. The workbook documents 698 missing cells in each event column and 1% random label flips for their values.

## Model Inputs

The final model contract contains exactly seven features:

1. `Soil Moisture 1`
2. `Soil Moisture 2`
3. `Soil Temp1`
4. `Soil Temp2`
5. `Env Temp`
6. `Humidity`
7. `LDR`

`Timestamp`, `Keladi`, and `Jasmine` are excluded from model inputs.

## Missing Values and Cleaning

| Column | Missing values |
|---|---:|
| `Soil Moisture 1` | 2,514 |
| `Soil Moisture 2` | 2,514 |
| `Soil Temp1` | 2,514 |
| `Soil Temp2` | 2,514 |
| `Env Temp` | 2,514 |
| `Humidity` | 2,514 |
| `LDR` | 2,514 |
| `Keladi` | 698 |
| `Jasmine` | 698 |
| `Best Time` | 0 |

There are 16,621 rows with at least one missing sensor input and no rows with every sensor input missing.

The implementation applies these documented fault-code replacements before imputation:

- Replace `Soil Temp1` and `Soil Temp2` values of `-127` or `85` with missing.
- Replace `Env Temp` values below 1 and exactly 114 with missing.
- Replace `Humidity` values above 100 with missing.
- Replace humidity with missing for paired failed-DHT rows where `Env Temp < 1` and `Humidity == 0`.

Other endpoint readings and candidate outliers are retained because the workbook does not allow reliable row-by-row classification of those values as valid or invalid.

## Preprocessing and Data Leakage

The model uses a scikit-learn pipeline containing:

```text
SimpleImputer(strategy="median")
DecisionTreeClassifier(...)
```

The imputer is fitted only on training data. No scaling is used, as a decision tree does not require it. No target values are imputed or generated.

The fixed fault-code cleaning is outside the serialized estimator pipeline. The `prepare_model_features()` function must be applied consistently to future model input.

There is no direct timestamp or target leakage: `Timestamp` is excluded from model features. However, sensor readings—especially LDR—can act as indirect proxies for time of day because `Best Time` itself is defined by collection time.

## Train/Test Split

The split is:

- First 111,744 rows: training
- Final 27,936 rows: test
- No shuffling
- Test period: 2026-07-28 14:24 through 2026-08-16 23:59
- Default test fraction: 0.20

The split is implemented by [`src/preprocessing.py`](src/preprocessing.py), using the timestamp-ordered dataframe and `boundary = int(len(dataframe) * (1 - test_size))`.

It is chronological in the supplied reconstructed series. It is not independent validation across new seasons, locations, devices, or fields.

## Models

### Baseline

- Library: scikit-learn
- Algorithm: `DummyClassifier`
- Strategy: `most_frequent`
- Random state: not applicable

### Final Model

- Library: scikit-learn
- Algorithm: `DecisionTreeClassifier`
- `max_depth=5`
- `min_samples_leaf=100`
- `random_state=429`
- Imputation: training-only median imputation

The baseline and final model are both fitted in [`src/train.py`](src/train.py). No other trained models are implemented. The fitted artifact is saved to [`models/trained_model.joblib`](models/trained_model.joblib).

## Evaluation Results

Results use class 1 as the positive class for precision, recall, and F1.

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Most-frequent baseline | 0.751718 | 0.751718 | 1.000000 | 0.858264 | 0.429132 |
| Decision Tree | 0.810102 | 0.877883 | 0.868143 | 0.872986 | 0.748439 |

The complete JSON metrics are in [`outputs/evaluation/metrics.json`](outputs/evaluation/metrics.json).

### Per-Class Decision-Tree Report

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 0.613754 | 0.634371 | 0.623892 | 6,936 |
| 1 | 0.877883 | 0.868143 | 0.872986 | 21,000 |
| Macro average | 0.745818 | 0.751257 | 0.748439 | 27,936 |
| Weighted average | 0.812305 | 0.810102 | 0.811140 | 27,936 |

The complete report is in [`outputs/evaluation/classification_report.json`](outputs/evaluation/classification_report.json).

### Confusion Matrix

Rows are actual classes and columns are predicted classes:

```text
                 Predicted 0  Predicted 1
Actual 0              4,400        2,536
Actual 1              2,769       18,231
```

The decision tree makes 5,305 errors out of 27,936 test records: an 18.99% misclassification rate.

For class 1 as positive:

- False positives: 2,536
- False negatives: 2,769

The baseline's confusion matrix is:

```text
                 Predicted 0  Predicted 1
Actual 0                  0        6,936
Actual 1                  0       21,000
```

### Supporting Evaluation Files

- [`outputs/evaluation/metrics.json`](outputs/evaluation/metrics.json) - aggregate metrics and confusion matrices
- [`outputs/evaluation/classification_report.json`](outputs/evaluation/classification_report.json) - per-class, macro, and weighted reports
- [`outputs/evaluation/test_predictions.csv`](outputs/evaluation/test_predictions.csv) - timestamp, actual, tree prediction, baseline prediction, and error flag
- [`outputs/evaluation/error_analysis_by_hour.csv`](outputs/evaluation/error_analysis_by_hour.csv) - hourly observations, errors, and error rates
- [`outputs/evaluation/training_summary.json`](outputs/evaluation/training_summary.json) - split summary and saved metrics
- [`outputs/evaluation/feature_importance.csv`](outputs/evaluation/feature_importance.csv) - impurity-based tree feature importance

The saved impurity importance is led by LDR at 0.816094. It is a model-association measure, not a causal or agronomic finding.

## Generated Visualizations

All plots are stored in [`outputs/figures/`](outputs/figures/).

| File | What it demonstrates |
|---|---|
| [`sensor_distributions.png`](outputs/figures/sensor_distributions.png) | Distribution of the seven sensor features, with histograms and KDE curves |
| [`missing_values.png`](outputs/figures/missing_values.png) | Missing percentage by column and sampled missingness pattern |
| [`correlation_heatmap.png`](outputs/figures/correlation_heatmap.png) | Correlation among sensors and label columns |
| [`soil_moisture_timeline.png`](outputs/figures/soil_moisture_timeline.png) | Both soil-moisture readings during the first three recorded days |
| [`environmental_hourly_profiles.png`](outputs/figures/environmental_hourly_profiles.png) | Hourly mean air temperature, humidity, and LDR |
| [`target_distribution.png`](outputs/figures/target_distribution.png) | Full-dataset class 0 and class 1 distribution |
| [`confusion_matrix.png`](outputs/figures/confusion_matrix.png) | Decision-tree holdout confusion matrix |
| [`model_performance_comparison.png`](outputs/figures/model_performance_comparison.png) | Baseline versus decision-tree metrics |
| [`test_predictions_timeline.png`](outputs/figures/test_predictions_timeline.png) | Actual versus predicted labels during the first two holdout days |
| [`error_rate_by_hour.png`](outputs/figures/error_rate_by_hour.png) | Hourly decision-tree error rate on the holdout |

## Streamlit Results Dashboard

The dashboard reads saved metrics and figures; it does not retrain the model or create new predictions.

Pages:

1. Overview
2. Model Performance
3. Prediction Analysis
4. Sensor and Feature Analysis
5. Hourly Error Analysis
6. Dataset and Methodology

Launch it from the project root:

```powershell
streamlit run dashboard.py
```

The dashboard shows missing-artifact notices when saved files cannot be loaded.

## Technology Stack

- Python
- pandas
- NumPy
- scikit-learn
- openpyxl
- Matplotlib
- Seaborn
- Joblib
- Jupyter
- Streamlit
- Plotly

## Project Structure

```text
.
├── dashboard.py
├── README.md
├── requirements.txt
├── result-analysis.md
├── dataset/
│   └── dataset.xlsx
├── models/
│   └── trained_model.joblib
├── notebooks/
│   └── smart_irrigation_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   ├── dashboard_data.py
│   ├── dashboard_components.py
│   └── dashboard_pages.py
└── outputs/
    ├── evaluation/
    └── figures/
```

## Installation

Python 3.10 or newer is recommended.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Notebook

Open [`notebooks/smart_irrigation_analysis.ipynb`](notebooks/smart_irrigation_analysis.ipynb) in VS Code or Jupyter and run all cells from top to bottom.

The notebook loads the workbook, generates the profile, runs the training workflow, displays saved metrics, reloads the model, and verifies the seven-column input contract.

## Retrain and Evaluate

From the project root:

```powershell
python -m src.train
```

Optional custom paths:

```powershell
python -m src.train --data dataset\dataset.xlsx --test-size 0.2
```

Re-evaluate the existing artifact:

```powershell
python -m src.evaluate --data dataset\dataset.xlsx --model models\trained_model.joblib
```

Rerunning the workflow overwrites the generated model and evaluation outputs.

## Limitations

### Dataset Limitations

- Semi-synthetic data
- Simulated soil moisture and irrigation targets
- Environmental sensor values derived from real logs and reconstructed schedules
- Injected noise, missing values, outliers, and label flips
- Retained days placed back-to-back
- Only 97 workbook-mapped days, including 88 indoor and 9 outdoor days

### Target Limitations

- `Best Time` is deterministic collection-time information
- It is not an independently labeled plant-water-need outcome
- It is not a validated irrigation-effectiveness label
- Class 1 combines more than one schedule category

### Model and Evaluation Limitations

- One chronological holdout rather than cross-validation or independent field tests
- No hyperparameter search or external calibration
- Moderate class-0 performance
- Sensor patterns may proxy for time of day
- Feature importance measures impurity association, not causation
- No repeated holdouts or confidence intervals

### Deployment Limitations

- No physical controller or pump
- No live sensor pipeline
- No safety interlocks
- No independent agronomic validation
- No evidence that the model improves real irrigation outcomes

## Academic Use

The project is suitable for a course demonstration of data profiling, time-aware splitting, preprocessing, baseline comparison, decision-tree classification, error analysis, and saved-result visualization.

It must not be described as:

- Predicting actual plant water requirements
- Predicting pump status
- Measuring irrigation effectiveness
- A production-ready irrigation controller
- Field-validated smart-irrigation advice

For real deployment, the project would first need independently collected sensor and soil-water or irrigation-outcome labels, calibration, cross-season/device validation, and a fail-safe controller with manual overrides.
