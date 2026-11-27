# 🦟 Mosquito Dashboard — with Machine Learning Outbreak Risk Classifier

An interactive **Streamlit** dashboard companion to the research paper:

> **"Bi-Directional LSTM with Attention Mechanism for Climate-Driven Mosquito
> Population Dynamics Forecasting Using NASA POWER and WHO Dengue Datasets."**

The dashboard visualizes climate-driven mosquito population dynamics, compares
forecasting models (ARIMA, LSTM, GRU, and Bi-LSTM + Attention), presents an
interactive outbreak risk map, **and now includes a complete, self-contained
Machine Learning pipeline** that trains real scikit-learn/XGBoost classifiers
on the dataset to predict outbreak risk — all wrapped in a modern dark
**glassmorphism** UI.

---

## ✨ Features

- 🎨 **Modern glassmorphism dark UI** with neon accent gradients and a blurred glass-panel aesthetic
- 📊 **Animated KPI cards** (temperature, humidity, rainfall, wind speed, population, risk level)
- 🧭 **Sidebar filters**: Country, State/Region, Date range, Forecast horizon (days)
- 📈 **Plotly interactive charts** for all climate variables
- 🔮 **Actual vs Predicted** mosquito population chart (Bi-LSTM/ARIMA/LSTM/GRU) with a future forecast band
- 🔥 **Correlation heatmap** across climate & epidemiological variables
- 🗺️ **Interactive, API-key-free outbreak risk map** with color-coded risk markers
- 🤖 **NEW — Machine Learning Risk Prediction tab**:
  - Full data-cleaning pipeline (missing values, duplicates, outliers)
  - Categorical encoding + Min-Max normalization
  - 80/20 train/test split (`random_state=42`)
  - Trains **Random Forest, Decision Tree, Logistic Regression**, and
    **XGBoost** (if installed) classifiers and auto-selects the best one by F1 score
  - Displays Accuracy, Precision, Recall, F1, Confusion Matrix, ROC Curve, Feature Importance
  - **Manual prediction form** — enter climate/case values and get a live
    outbreak-risk prediction + probability from the saved model
  - One-click **Retrain Model** button
- 📤 **CSV upload** for custom climate data preview
- 📥 **CSV / PDF download** of filtered data and a summary report
- 📱 **Responsive design** for desktop and mobile browsers

---

## 📁 Project Structure

```
Mosquito_Dashboard/
│
├── app.py                        # Main Streamlit application (all dashboard tabs)
├── requirements.txt              # Python dependencies
├── style.css                     # Glassmorphism dark theme
├── README.md                     # This file
│
├── src/
│   └── ml_pipeline.py            # Modular ML pipeline: cleaning, encoding, scaling,
│                                  # training, evaluation, and inference helpers
│
├── models/
│   ├── best_model.pkl            # Best-performing trained classifier
│   └── preprocessing.pkl         # Fitted encoders + scaler + metadata (for live predictions)
│
├── data/
│   ├── Mosquito_Dashboard_Data.xlsx  # Source workbook (uploaded dataset)
│   ├── climate_data.csv          # Used by the Climate Analysis / Map tabs
│   ├── prediction.csv            # Used by the Population Forecast tab
│   ├── cleaned_dataset.xlsx      # After missing-value/duplicate/outlier handling
│   ├── normalized_dataset.xlsx   # After encoding + Min-Max scaling
│   ├── training_data.xlsx        # 80% split
│   └── testing_data.xlsx         # 20% split
│
├── reports/
│   ├── model_metrics.xlsx        # Accuracy/Precision/Recall/F1 for every trained model
│   └── predictions.xlsx          # Actual vs Predicted vs Probability (test set)
│
├── graphs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
└── images/
    ├── logo.png
    ├── mosquito.png
    └── background.jpg
```

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> `xgboost` is optional. If it fails to install on your platform, the ML
> pipeline automatically skips it and trains only with Random Forest,
> Decision Tree, and Logistic Regression.

### 2. (Optional) Run the ML pipeline once from the command line

This generates all `data/`, `models/`, `reports/`, and `graphs/` artifacts
before you even open the dashboard:

```bash
python src/ml_pipeline.py
```

You should see output similar to:
```
✅ Pipeline completed successfully.
   Total records   : 16200
   Training records: 12960
   Testing records : 3240
   Best model      : Random Forest

Model comparison:
         Model Name  Accuracy  Precision   Recall  F1 Score
      Random Forest  0.961111   0.941230 0.944646  0.942935
Logistic Regression  0.948148   0.926874 0.920145  0.923497
      Decision Tree  0.938580   0.904208 0.916515  0.910320
```

### 3. Run the dashboard

```bash
python -m streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. If you skipped step 2, just
open the **🤖 ML Risk Prediction** tab and click **Retrain Model** — the
pipeline will run automatically and every artifact will be created for you.

---

## 🧠 The ML Pipeline (`src/ml_pipeline.py`)

**Task.** Binary classification of **Outbreak_Risk** (1 = High Risk, 0 = Not
High Risk) for a given day/region, using climate + epidemiological features.
The label is derived from the historical `Mosquito_Population` distribution
(top tertile = High Risk) — the same risk concept already used elsewhere in
the dashboard's outbreak map.

**Features used:** `Temperature_C, Humidity_pct, Rainfall_mm, WindSpeed_kmh,
Dengue_Cases, Country, State, Month`
(`Mosquito_Population` itself is excluded from the features since the target
is derived from it — including it would leak the answer.)

**Pipeline stages:**

1. **Load** — reads the `Climate_Data` sheet of the uploaded Excel workbook.
2. **Clean**
   - Missing values → median (numeric) / mode (categorical) imputation
   - Duplicate rows → dropped
   - Outliers → removed via the IQR rule (3×IQR, conservative) on all numeric columns
3. **Encode** — `Country` and `State` label-encoded
4. **Scale** — all numeric features Min-Max scaled to [0, 1]
5. **Split** — 80% train / 20% test, `random_state=42`, stratified on the target
6. **Train** — Random Forest, Decision Tree, Logistic Regression, XGBoost (if installed)
7. **Evaluate** — Accuracy, Precision, Recall, F1 for every model; the model
   with the highest F1 score is selected as `best_model.pkl`
8. **Report** — confusion matrix, ROC curve, and feature-importance graphs
   for the best model; `model_metrics.xlsx` and `predictions.xlsx` written to `reports/`
9. **Persist** — `best_model.pkl` + `preprocessing.pkl` saved to `models/` so
   the dashboard's manual prediction form can transform new input identically
   to how the training data was transformed.

All functions are independently importable, e.g.:

```python
from src.ml_pipeline import run_full_pipeline, load_artifacts, transform_manual_input

summary = run_full_pipeline()          # retrain everything
artifacts = load_artifacts()           # load model + metrics + graphs for display
```

---

## 🗂️ Data Notes

The bundled climate/prediction CSVs are **synthetically generated** to
emulate NASA POWER climate records and WHO dengue surveillance data (daily
temperature, humidity, rainfall, wind speed, and lagged mosquito population
dynamics across 5 countries and their states/regions).

**`climate_data.csv` / `Climate_Data` sheet columns:**
`Date, Country, State, Temperature_C, Humidity_pct, Rainfall_mm, WindSpeed_kmh, Mosquito_Population, Dengue_Cases`

**`prediction.csv` columns:**
`Date, Country, State, Actual_Population, ARIMA_Pred, LSTM_Pred, GRU_Pred, BiLSTM_Attention_Pred`

You can also upload your own CSV directly from the sidebar for a quick preview
in the **Data & Export** tab.

---

## 🧠 Time-Series Model Summary (existing forecasting comparison)

| Model                 | RMSE  | MAE   | R²   |
|------------------------|-------|-------|------|
| ARIMA                  | 46.8  | 37.2  | 0.71 |
| LSTM                   | 31.4  | 24.6  | 0.85 |
| GRU                    | 29.1  | 22.8  | 0.87 |
| **Bi-LSTM + Attention**| **14.6** | **10.9** | **0.96** |

This time-series comparison is unrelated to the new classification pipeline
above; it reflects the pre-computed results referenced in the source
research paper and is unchanged in this update.

---

## 🛠️ Tech Stack

- [Streamlit](https://streamlit.io/) — application framework
- [Plotly](https://plotly.com/python/) — interactive charts
- [Plotly](https://plotly.com/python/) — interactive, API-key-free map visualization
- [fpdf2](https://pyfpdf.github.io/fpdf2/) — PDF report generation
- [Pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/) — data processing
- [scikit-learn](https://scikit-learn.org/) — Random Forest, Decision Tree, Logistic Regression, metrics
- [XGBoost](https://xgboost.readthedocs.io/) — optional gradient-boosted classifier
- [Matplotlib](https://matplotlib.org/) — confusion matrix / ROC / feature-importance graphs
- [openpyxl](https://openpyxl.readthedocs.io/) — Excel read/write

---

## ❓ Troubleshooting

- **"No trained model found yet"** in the ML tab → click **Retrain Model**,
  or run `python src/ml_pipeline.py` from the project root once.
- **XGBoost not installed** → the pipeline automatically skips it; no action needed.
- **`ModuleNotFoundError: No module named 'src'`** → make sure you launch
  Streamlit from the project root (`Mosquito_Dashboard/`), i.e. run
  `streamlit run app.py` from inside that folder.

---

## 📄 License

This project is provided for academic and demonstration purposes to accompany
the referenced research paper.
