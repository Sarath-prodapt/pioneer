# Predict Airbnb Nightly Prices in New York City (Metaflow)

This repo contains an end-to-end (train → evaluate → drift report → serve) workflow for predicting **Airbnb nightly prices in NYC** using the **AB_NYC_2019** dataset.

## Deliverables

- `nyc_airbnb_flow.py` – complete Metaflow flow (9 stages)
- `notebooks/run_inspection_and_cards.ipynb` – run inspection + cards walkthrough
- `reports/drift_report.html` – drift report (train split vs test split demo)
- `service/app.py` – FastAPI inference endpoint
- `README.md` – explanation + screenshots of the 9 stages

## Quickstart

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Put the dataset in the repo root
Expected file name: `AB_NYC_2019.csv`

### 3) Run the Metaflow pipeline
```bash
python nyc_airbnb_flow.py run --data_path AB_NYC_2019.csv
```

Artifacts produced:
- `artifacts/model.joblib`
- `artifacts/schema.json`
- `artifacts/metrics.json`
- `reports/drift_report.html`

### 4) Start the inference API
```bash
uvicorn service.app:app --reload --port 8000
```

Test prediction:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @artifacts/sample_request.json
```

Open interactive docs:
- http://127.0.0.1:8000/docs

---

## Pipeline stages (all 9)

![Flow stages](docs_images/flow_stages.png)

### 1. `start`
- Initializes run metadata and ensures output folders exist (`artifacts/`, `reports/`).

### 2. `ingest`
- Loads `AB_NYC_2019.csv` into a pandas DataFrame.
- Performs basic sanity checks (e.g., ensures `price` exists).

### 3. `clean`
- Drops high-cardinality identifiers and free-text columns that aren’t stable predictors:
  - `id`, `name`, `host_id`, `host_name`, `last_review`
- Caps extreme outliers in `price` at the 99.5th percentile (stability for training).

### 4. `featurize`
- Adds lightweight engineered features:
  - `min_nights_log1p = log1p(minimum_nights)`
  - `availability_ratio = availability_365 / 365`
- Separates **X** and **y**.
- Detects categorical vs numeric columns automatically.

### 5. `split`
- Creates **train / val / test** splits using `random_state=42`.
- Default: 70% train, 15% val, 15% test.

### 6. `train`
- Builds a scikit-learn pipeline:
  - Numeric: median imputation
  - Categorical: most-frequent imputation + one-hot encoding
  - Model: `XGBRegressor`
- Uses a log transform on the target (`log1p`) via `TransformedTargetRegressor`.
- Saves:
  - `artifacts/model.joblib`
  - `artifacts/schema.json`

### 7. `evaluate`  ✅ (Card)
- Computes regression metrics on **val** and **test**:
  - MAE, RMSE, R²
- Writes `artifacts/metrics.json`
- Publishes a **Metaflow card** with the metrics summary.

![Metrics example](docs_images/metrics.png)

### 8. `drift` ✅ (Card + HTML report)
- Computes drift between **train** and **test** feature distributions (demo setup):
  - Numeric: PSI + KS test
  - Categorical: Jensen–Shannon divergence
- Writes: `reports/drift_report.html`
- Publishes a **Metaflow card** showing top drift signals.

Open: `reports/drift_report.html` in your browser.

### 9. `end`
- Prints artifact locations and finishes the run.

---

## Notebook: Run inspection + Cards

Open:
- `notebooks/run_inspection_and_cards.ipynb`

It shows:
- How to run the flow from a notebook
- How to use `metaflow.Flow(...)` to inspect:
  - latest run id
  - step list
  - `val_metrics`, `test_metrics`
  - `drift_report_path`
- Guidance on opening cards in your Metaflow UI / tooling (and capturing screenshots).

---

## FastAPI inference service

File:
- `service/app.py`

Endpoints:
- `GET /health`
- `POST /predict` – predict nightly price for one record
- `POST /drift` – lightweight drift scoring for a batch (compares to training reference stats)

---

## Repo structure

```
.
├── nyc_airbnb_flow.py
├── AB_NYC_2019.csv
├── artifacts/
│   ├── model.joblib
│   ├── schema.json
│   ├── metrics.json
│   └── sample_request.json
├── reports/
│   └── drift_report.html
├── service/
│   └── app.py
├── notebooks/
│   └── run_inspection_and_cards.ipynb
├── docs_images/
│   ├── flow_stages.png
│   └── metrics.png
└── requirements.txt
```

---

## Notes for your submission

To fully satisfy the "screenshots" requirement in your assignment, capture and add these into the README after running locally:
1) Metaflow card for `evaluate`  
2) Metaflow card for `drift`  
3) Browser view of `reports/drift_report.html`  
4) FastAPI `/docs` page showing the `/predict` endpoint  

