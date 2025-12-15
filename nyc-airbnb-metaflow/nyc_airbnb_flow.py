
"""
nyc_airbnb_flow.py
Metaflow pipeline to predict Airbnb nightly prices in NYC (AB_NYC_2019 dataset).

9 stages (Metaflow steps):
1) start
2) ingest
3) clean
4) featurize
5) split
6) train
7) evaluate
8) drift
9) end
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from metaflow import FlowSpec, Parameter, step, card, current
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor

import matplotlib.pyplot as plt
import base64
import io
from scipy import stats
import joblib


ROOT = Path(__file__).resolve().parent


def _ensure_dirs():
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)


def _metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred, squared=False)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if expected.size == 0 or actual.size == 0:
        return float("nan")

    qs = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(expected, qs))
    if breakpoints.size < 3:
        mn, mx = float(np.min(expected)), float(np.max(expected))
        breakpoints = np.linspace(mn, mx + 1e-9, bins + 1)

    exp_counts = np.histogram(expected, bins=breakpoints)[0].astype(float)
    act_counts = np.histogram(actual, bins=breakpoints)[0].astype(float)

    exp_perc = np.clip(exp_counts / exp_counts.sum(), 1e-6, None)
    act_perc = np.clip(act_counts / act_counts.sum(), 1e-6, None)
    return float(np.sum((act_perc - exp_perc) * np.log(act_perc / exp_perc)))


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = np.clip(p, 1e-12, None)
    q = np.clip(q, 1e-12, None)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * stats.entropy(p, m) + 0.5 * stats.entropy(q, m))


class NYC_Airbnb_Flow(FlowSpec):
    """
    Run:
      python nyc_airbnb_flow.py run --data_path AB_NYC_2019.csv
    Inspect:
      python nyc_airbnb_flow.py show
    """

    data_path = Parameter(
        "data_path",
        help="Path to AB_NYC_2019.csv",
        default="AB_NYC_2019.csv",
        type=str,
    )

    test_size = Parameter("test_size", default=0.15, type=float)
    val_size = Parameter("val_size", default=0.15, type=float)
    random_state = Parameter("random_state", default=42, type=int)

    @step
    def start(self):
        _ensure_dirs()
        self.run_id = current.run_id
        self.start_time = datetime.utcnow().isoformat() + "Z"
        self.next(self.ingest)

    @step
    def ingest(self):
        # Load data
        df = pd.read_csv(self.data_path)
        self.raw_shape = df.shape

        # Basic target + column sanity checks
        if "price" not in df.columns:
            raise ValueError("Expected a 'price' column in the dataset")

        self.df = df
        self.next(self.clean)

    @step
    def clean(self):
        df = self.df.copy()

        # Drop obviously non-predictive / high-cardinality text identifiers
        self.drop_cols = [c for c in ["id", "name", "host_id", "host_name", "last_review"] if c in df.columns]
        df = df.drop(columns=self.drop_cols)

        # Target cleanup: cap extreme outliers (keeps training stable for the assignment)
        y = df["price"].astype(float)
        cap = float(y.quantile(0.995))
        df["price"] = y.clip(upper=cap)

        self.cleaned_shape = df.shape
        self.df = df
        self.price_cap = cap
        self.next(self.featurize)

    @step
    def featurize(self):
        df = self.df.copy()

        # Simple engineered features (portable and explainable)
        if "minimum_nights" in df.columns and "availability_365" in df.columns:
            df["min_nights_log1p"] = np.log1p(df["minimum_nights"])
            df["availability_ratio"] = df["availability_365"] / 365.0

        # Separate X/y
        self.y = df["price"].astype(float)
        self.X = df.drop(columns=["price"])

        # Identify feature types
        self.cat_cols = [c for c in self.X.columns if self.X[c].dtype == "object"]
        self.num_cols = [c for c in self.X.columns if c not in self.cat_cols]

        self.next(self.split)

    @step
    def split(self):
        X_train, X_temp, y_train, y_temp = train_test_split(
            self.X, self.y,
            test_size=(self.test_size + self.val_size),
            random_state=self.random_state,
        )
        # Split temp into val/test
        rel_test = self.test_size / (self.test_size + self.val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=rel_test,
            random_state=self.random_state,
        )

        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_test, y_test

        self.next(self.train)

    @step
    def train(self):
        preprocess = ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]), self.num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), self.cat_cols),
        ])

        xgb = XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=self.random_state,
            n_jobs=4,
        )

        # Train in log space to reduce skew, but predict in price space
        model = TransformedTargetRegressor(
            regressor=Pipeline([("prep", preprocess), ("model", xgb)]),
            func=np.log1p,
            inverse_func=np.expm1,
        )

        model.fit(self.X_train, self.y_train)

        # Persist model artifact
        model_path = ROOT / "artifacts" / "model.joblib"
        joblib.dump(model, model_path)

        schema = {
            "features": list(self.X.columns),
            "categorical": self.cat_cols,
            "numerical": self.num_cols,
            "dropped": self.drop_cols,
            "target": "price",
            "target_transform": "log1p",
            "price_cap": self.price_cap,
        }
        (ROOT / "artifacts" / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

        self.model_path = str(model_path)
        self.schema = schema
        self.next(self.evaluate)

    @card(type="blank")
    @step
    def evaluate(self):
        model = joblib.load(self.model_path)

        pred_val = model.predict(self.X_val)
        pred_test = model.predict(self.X_test)

        self.val_metrics = _metrics(self.y_val, pred_val)
        self.test_metrics = _metrics(self.y_test, pred_test)

        (ROOT / "artifacts" / "metrics.json").write_text(
            json.dumps({"validation": self.val_metrics, "test": self.test_metrics}, indent=2),
            encoding="utf-8",
        )

        # Card content (simple, portable HTML)
        html = f"""
        <h2>NYC Airbnb Price Model – Evaluation</h2>
        <p><b>Run:</b> {current.run_id} / <b>Step:</b> {current.step_name}</p>
        <h3>Validation</h3>
        <ul>
            <li>MAE: {self.val_metrics["MAE"]:.2f}</li>
            <li>RMSE: {self.val_metrics["RMSE"]:.2f}</li>
            <li>R²: {self.val_metrics["R2"]:.3f}</li>
        </ul>
        <h3>Test</h3>
        <ul>
            <li>MAE: {self.test_metrics["MAE"]:.2f}</li>
            <li>RMSE: {self.test_metrics["RMSE"]:.2f}</li>
            <li>R²: {self.test_metrics["R2"]:.3f}</li>
        </ul>
        """
        current.card.append(html)

        self.next(self.drift)

    @card(type="blank")
    @step
    def drift(self):
        """
        Drift stage: compares TRAIN vs TEST distributions.
        In production, replace TEST with recent inference payloads stored in a feature store / logs.
        """
        train_df = self.X_train.copy()
        test_df = self.X_test.copy()

        rows = []
        for col in self.num_cols:
            ks = stats.ks_2samp(
                pd.to_numeric(train_df[col], errors="coerce").dropna(),
                pd.to_numeric(test_df[col], errors="coerce").dropna()
            )
            rows.append({
                "feature": col,
                "type": "numeric",
                "ks_stat": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
                "psi": _psi(pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=float),
                            pd.to_numeric(test_df[col], errors="coerce").to_numpy(dtype=float)),
                "js_div": np.nan
            })

        for col in self.cat_cols:
            tr = train_df[col].fillna("<<MISSING>>").astype(str)
            te = test_df[col].fillna("<<MISSING>>").astype(str)
            cats = sorted(set(tr.unique()).union(set(te.unique())))
            tr_counts = tr.value_counts().reindex(cats, fill_value=0).values
            te_counts = te.value_counts().reindex(cats, fill_value=0).values
            rows.append({
                "feature": col,
                "type": "categorical",
                "ks_stat": np.nan,
                "ks_pvalue": np.nan,
                "psi": np.nan,
                "js_div": _js_divergence(tr_counts, te_counts)
            })

        drift_df = pd.DataFrame(rows)
        drift_df["drift_score"] = drift_df.apply(
            lambda r: r["psi"] if r["type"] == "numeric" else r["js_div"], axis=1
        )
        drift_df = drift_df.sort_values("drift_score", ascending=False)
        self.drift_top = drift_df.head(20).to_dict(orient="records")

        # Simple plots for top 3
        plots = []
        for _, r in drift_df.head(3).iterrows():
            col = r["feature"]
            if r["type"] == "numeric":
                fig = plt.figure()
                plt.hist(pd.to_numeric(train_df[col], errors="coerce").dropna(), bins=30, alpha=0.5, label="train")
                plt.hist(pd.to_numeric(test_df[col], errors="coerce").dropna(), bins=30, alpha=0.5, label="test")
                plt.title(f"Distribution: {col}")
                plt.legend()
                plots.append((col, _fig_to_base64(fig)))
            else:
                tr = train_df[col].fillna("<<MISSING>>").astype(str).value_counts().head(15)
                te = test_df[col].fillna("<<MISSING>>").astype(str).value_counts().head(15)
                cats = sorted(set(tr.index).union(set(te.index)))
                fig = plt.figure(figsize=(8, 4))
                x = np.arange(len(cats))
                plt.bar(x - 0.2, [tr.get(c, 0) for c in cats], width=0.4, label="train")
                plt.bar(x + 0.2, [te.get(c, 0) for c in cats], width=0.4, label="test")
                plt.xticks(x, cats, rotation=45, ha="right")
                plt.title(f"Top categories: {col}")
                plt.legend()
                plots.append((col, _fig_to_base64(fig)))

        # Write a standalone HTML report to /reports/drift_report.html
        report_path = ROOT / "reports" / "drift_report.html"
        top_table_html = drift_df.head(20).to_html(index=False, float_format=lambda x: f"{x:.6g}")

        plots_html = "\n".join(
            [f"<h3>{col}</h3><img src='data:image/png;base64,{b64}' style='max-width:100%;height:auto;'/>"
             for col, b64 in plots]
        )

        html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>NYC Airbnb Drift Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 8px; }}
th {{ background: #f2f2f2; text-align: left; }}
.small {{ color: #555; }}
</style>
</head>
<body>
<h1>NYC Airbnb Drift Report</h1>
<p class="small">Run: {current.run_id} | Generated: {datetime.utcnow().isoformat()}Z</p>
<p class="small">Comparison: <b>train split</b> vs <b>test split</b>.</p>

<h2>Top Drift Signals</h2>
{top_table_html}

<h2>Distribution Plots</h2>
{plots_html}

</body>
</html>
"""
        report_path.write_text(html, encoding="utf-8")
        self.drift_report_path = str(report_path)

        # Card content
        current.card.append(f"<h2>Drift Summary</h2><p>Report saved to: <code>{self.drift_report_path}</code></p>")
        current.card.append(top_table_html)

        self.next(self.end)

    @step
    def end(self):
        self.end_time = datetime.utcnow().isoformat() + "Z"
        print("Flow complete.")
        print(f"Artifacts: {ROOT / 'artifacts'}")
        print(f"Drift report: {ROOT / 'reports' / 'drift_report.html'}")


if __name__ == "__main__":
    NYC_Airbnb_Flow()
