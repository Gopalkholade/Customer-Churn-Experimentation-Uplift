# Project Flow — Project 2: End-to-End Customer Churn, Experimentation & Uplift Platform

Companion to `Guide/copilot-instructions.md`. Execute phases in order; each has **deliverables**, **acceptance**, **verification**.
Keep a reproducible pipeline; commit per phase.

## Choose dataset (Phase 1 output)
Pick **one** multi-million-row behavioral dataset, document source + license + download script, keep raw data out of git:
- **E-commerce clickstream:** e.g. REES46 / "eCommerce events" (multi-million `view/cart/purchase` events with user/session/time) → churn = no purchase in horizon.
- **Telecom churn:** e.g. Kaggle "Telco/Telecom Churn" variants **plus** a synthetic multi-million-row event log if needed → churn label.
Define **churn horizon** + **observation window** explicitly; document label construction.

## Repo target structure

```
customer-churn-experimentation-uplift/
├── Guide/                         # this doc + copilot-instructions.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── Dockerfile
├── .github/workflows/ci.yml
├── README.md
├── data/  (gitignored; download script + schema docs)   data/README.md
├── pipelines/
│   ├── ingest.py                  # download/load raw (Spark)
│   ├── build_features.py          # PySpark rolling-window feature engineering -> feature table
│   └── train_models.py            # CatBoost + LightGBM + MLflow + SHAP
├── src/churn/
│   ├── features.py                # feature logic (testable)
│   ├── modeling.py
│   ├── explain.py                 # SHAP
│   └── serving/api.py             # FastAPI
├── analytics/
│   ├── ab_testing.py              # sample size, hypothesis tests
│   ├── cuped.py                   # CUPED variance reduction
│   ├── cohort_retention.sql       # cohort retention SQL
│   ├── funnel.sql                 # funnel SQL
│   └── report.py                  # run analytics, save results
├── sql/  (reusable queries)       # same as analytics/*.sql or here
├── dashboard/
│   ├── streamlit_app.py           # OR Power BI .pbix + screenshots
│   └── screenshots/…
├── tests/…
└── evals/…
```

## Phases

### Phase 0 — Setup
- Repo skeleton; Python 3.11+; pinned deps; `ruff`+`mypy`+`pytest`; `.env.example`; `.gitignore` (data, mlruns, artifacts).
- **Verify:** lint/mypy/pytest green.

### Phase 1 — Data acquisition + churn definition
- Download real dataset (script); validate schema; define **churn horizon/label**, observation window; no leakage.
- **Deliverables:** `data/README`, ingest script, label doc. **Acceptance:** reproducible dataset; label rule written. **Verify:** schema checks; row counts; sample inspection.

### Phase 2 — Big Data Prep (PySpark on Databricks CE)
- PySpark job `build_features.py` (runnable on **Databricks Community Edition** + locally). 
- **Rolling-window features** (Spark SQL/DataFrames): 7/14/30-day counts, recency/frequency/monetary, rolling avg/max, time-since-last, sessionization, tenure; **point-in-time correct**; avoid `collect()`.
- Output feature table (Parquet/Delta); schema doc; save **n≥ multi-million-row** evidence (counts). 
- **Acceptance:** feature table built; sample rows sane; no leakage test. **Verify:** small Spark fixture unit tests + run on full data; record counts.

### Phase 3 — Modeling & explainability (CatBoost/LightGBM + MLflow + SHAP)
- Train **CatBoost** + **LightGBM**; imbalance handling; proper split (no leakage); metrics **ROC-AUC/PR-AUC/F1/log-loss/calibration**. 
- **MLflow** params/metrics/artifacts + registry. 
- **SHAP**: global importance + individual drivers; saved figures; `explain(customer)`. 
- **Deliverables:** trained models, metrics table, SHAP plots, MLflow runs. **Acceptance:** honest metrics; reproducible; no leakage. **Verify:** `mlflow` run ids; rerun reproduces; leakage test.
- **(Optional, given "Uplift" in title):** add a simple uplift/treatment model variant **after** churn core is solid; keep clearly separate.

### Phase 4 — Product Analytics & Experimentation (dedicated module)
- `analytics/ab_testing.py`: **sample-size** + power; two-proportion z-test; t-test; chi-square; CIs; multiple-testing note. 
- `analytics/cuped.py`: **CUPED** with pre-experiment covariate; report variance reduction + adjusted lift; verify against raw. 
- `analytics/cohort_retention.sql` + `analytics/funnel.sql`: **cohort/funnel retention** queries; runnable (DuckDB/Spark/Databricks SQL); saved outputs. 
- **Deliverables:** module + SQL + `report.py` + tests + written interpretation. **Verify:** `pytest analytics`; numeric checks vs known cases; SQL runs. 

### Phase 5 — BI & serving
- **Containerized FastAPI** (Docker): `POST /predict` (+SHAP drivers), `GET /health`, batch; `docker build/run`. 
- **Executive dashboard** (**Power BI** preferred, or **Tableau/Streamlit**) **committed** + **screenshots**: churn KPIs, predicted churn, top drivers,
  cohort retention, funnel, experiment results. Small extracts in repo or documented connection. 
- **Verify:** `docker` runs; `/health`; `/predict` returns prob + drivers; dashboard renders from real outputs; screenshots present. 

### Phase 6 — CI + reproducibility
- **GitHub Actions**: lint (ruff) → mypy → `pytest` → light pipeline smoke test → docker build. 
- README reproduction; pinned env; fixed seeds; data hash/link; MLflow artifacts. 
- **Verify:** workflow green; fresh-clone reproduction per README. 

### Phase 7 — Docs
- README: dataset + license, churn definition, feature list, model + metrics table (real), SHAP, experimentation explanation (sizing/CUPED/cohort/funnel),
  serving + dashboard screenshots, how to run (local + Databricks CE + Docker), CI. **Verify:** honest, runnable.

## Skills this project proves (the gaps)

**PySpark** · **Databricks Community Edition** · lakehouse/Delta + Parquet · rolling-window/point-in-time feature engineering · **CatBoost + LightGBM** ·
**MLflow** · **SHAP** (global + individual) · **A/B test sizing + hypothesis testing + CUPED** · **cohort/funnel retention SQL** · (optional **uplift**) ·
**containerized FastAPI** · **Docker** · **Power BI/Tableau/Streamlit** executive dashboard + screenshots · **reproducible pipeline** · **CI**.
(Builds on your existing Python/pandas, CatBoost, MLflow, SQL, Streamlit, forecasting.)

## Definition of Done

Full pipeline reproducible; multi-million-row Spark prep; rolling-window features; CatBoost+LightGBM + MLflow + SHAP; analytics module
(sizing/CUPED/cohort/funnel SQL) + tests; containerized FastAPI; committed dashboard + screenshots; CI green; no leakage; no fabricated numbers;
no secrets/data committed; honest README.
