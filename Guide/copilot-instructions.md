# Copilot Instructions — Project 2: End-to-End Customer Churn, Experimentation & Uplift Platform

> Instructions for **GitHub Copilot** in this repository. Follow on every task.
> Project flow / step-by-step plan: see `Guide/project-flow.md`. Read it first.

## 1. Goal

Build a **unified analytical + predictive** project that goes beyond basic `.fit()` / `.predict()` notebooks. One repo that covers:
**big-data feature engineering → churn modeling with experiment tracking + explainability → product analytics & experimentation → BI serving.**

This project targets (currently-missing) skills: **PySpark**, **Databricks Community Edition**, **lakehouse / rolling-window feature engineering**,
**CatBoost/LightGBM**, **MLflow**, **SHAP**, **A/B test sizing + hypothesis testing + CUPED variance reduction**, **cohort/funnel retention SQL**,
**containerized FastAPI serving**, **Power BI / Tableau / Streamlit dashboard**, and **reproducible pipelines** — on top of existing Python/ML skills.

## 2. Requirements (all four are required)

### 2.1 Big Data Prep
- **PySpark on Databricks Community Edition** (notebook +/or spark-submit; also runnable locally `pip install pyspark`).
- **Multi-million-row behavioral dataset**: **e-commerce clickstream** OR **telecom churn**. Real public data; document source + license; keep raw data out of git (link + download script).
- **Engineer rolling-window features** in Spark SQL/DataFrames: e.g. 7/14/30-day event counts, recency/frequency/monetary (RFM), rolling averages/max, time-since-last, sessionization, cohort tenure; point-in-time correctness (no leakage).
- Persist feature table (Parquet/Delta); document schema. Use `spark` SQL for aggregations; avoid `collect()` on big data.

### 2.2 Modeling & Explainability
- Train **CatBoost** and **LightGBM** churn models. **No leakage**; sensible split (time-based or stratified); class imbalance handling; evaluation (ROC-AUC, PR-AUC, F1, log-loss, calibration).
- **MLflow tracking**: params, metrics, artifacts, model registry; reproducible runs.
- **SHAP**: global feature importance + **individual customer churn drivers** (force/waterfall for sample customers); saved plots + a `explain` function.
- (Optional) **uplift modeling** hook given project name — see note in Phase 4. Keep churn core first.

### 2.3 Product Analytics & Experimentation (dedicated statistical module)
A clearly separated module `analytics/` (+ SQL):
- **A/B test sizing**: sample-size calc given baseline rate, MDE, power, alpha; runtime estimate.
- **Hypothesis testing**: two-proportion z-test, t-test, chi-square; CIs; multiple-comparison note.
- **CUPED** variance reduction: use pre-experiment covariate; show variance reduction + adjusted effect; verify lift.
- **Cohort & funnel retention**: **SQL** queries (`cohort_retention.sql`, `funnel.sql`) producing retention tables/funnels; reusable; runnable on the feature/event data (DuckDB/Snowflake/Databricks SQL).
- Save results + a short written interpretation; tests for the stats functions.

### 2.4 BI & Serving
- **Containerized FastAPI** endpoint (Docker): `POST /predict` (features → churn probability + SHAP drivers), `GET /health`. Batch + single. 
- **Executive dashboard** in **Power BI** (preferred) **or Tableau / Streamlit**, **committed to the repo** with **screenshots**; shows churn KPIs,
  predicted churn, top drivers, cohort retention, funnel, experiment results. Keep data extracts in repo (small) or document connection.
- End-to-end reproducible; README explains how to run.

## 3. Tech stack

- **Spark:** PySpark (+ Spark SQL), **Databricks Community Edition**; Delta/Parquet. 
- **ML:** CatBoost, LightGBM, scikit-learn, pandas, NumPy; **MLflow**; **SHAP**; scipy/statsmodels (stats); **DuckDB** (local SQL on features).
- **Serving:** FastAPI + uvicorn + Docker. 
- **BI:** Power BI / Tableau / Streamlit. 
- **SQL:** ANSI-ish; Spark SQL + DuckDB. 
- Python 3.11+, typed, `pyproject.toml`, `ruff` + `mypy`, `pytest`. 

## 4. Coding standards

- `src/` layout; type hints; Pydantic for IO; no secrets in repo; `.env.example`. 
- **Reproducibility:** fixed seeds, pinned deps, versioned data (hash/link), MLflow run ids, saved artifacts. 
- **No data leakage**; point-in-time feature correctness; never train/eval on same rows; honest metric reporting; no fabricated numbers. 
- Tests for stats (CUPED, sizing, tests), feature engineering (small Spark fixtures), model smoke test, API test. ≥85% coverage. 
- Keep scoped; don't add unrequested features. Report what wasn't run. 

## 5. Verification commands

```bash
# big-data prep (local Spark; on Databricks CE run the same notebook/job)
python pipelines/build_features.py            # or spark-submit
# modeling + explainability
python pipelines/train_models.py              # MLflow + SHAP artifacts
# analytics + experimentation
pytest -q analytics tests
python -m analytics.report                    # A/B sizing, CUPED, cohort/funnel SQL outputs
# serving
docker build -t churn-api . && docker run -p 8000:8000 churn-api
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{...}'
# quality
ruff check . && ruff format --check . && mypy src && pytest -q
```
CI (GitHub Actions) runs lint + tests + (light) pipeline smoke test on push. See `Guide/project-flow.md`.

## 6. Reuse existing work

You already have **CatBoost** (`pubg_game_prediction`), **MLflow** (`Phishing-Detection`), **time-series forecasting**, **SQL/BI**, **Streamlit**,
**FastAPI-style** serving patterns, and strong **Python/pandas**. Reuse where sensible; **nothing here may invent results** — numbers come from runs.
Datasets must be real + sourced; screenshots of dashboards must be generated from actual outputs.

## 7. What NOT to do

No leakage; no fabricated metrics/screenshots; no committing large raw data or secrets; no claiming runs you didn't do; no removing tests to pass;
keep experimentation stats honest (report assumptions, CIs, multiple-testing); don't add unrequested features.
