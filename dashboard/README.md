# Executive dashboard

`streamlit_app.py` renders the committed results of the pipeline:

| Tab | Contents |
|---|---|
| Overview | event/user/purchaser KPIs, test churn rate, ROC-AUC, score distribution |
| Model performance | ROC-AUC/PR-AUC/F1/precision/recall/log-loss/Brier, ROC, PR, calibration, native importance |
| Drivers | SHAP global bar/beeswarm/importance, per-customer top drivers and waterfall |
| Retention & funnel | real monthly purchase-cohort heatmap and session funnel |
| Experiments & uplift | A/B sizing scenarios, synthetic experiment validation, synthetic uplift/Qini demo |

## Data sources

The app reads from `artifacts/` when available and otherwise falls back to the small
committed extracts in `dashboard/data/` (population by `python -m analytics.report`).
Raw event data is never required to view the dashboard.

## Run

```bash
# from the repository root
docker compose up dashboard        # http://localhost:8501

# or directly
streamlit run dashboard/streamlit_app.py
```

## Screenshots

`dashboard/screenshots/` contains real captures of the running app, generated from
the artefacts of the committed pipeline run. They are referenced from the README.

- `overview.png`
- `model_performance.png`
- `drivers.png`
- `retention_funnel.png`
- `experiments_uplift.png`

To refresh them, run the pipeline, start the dashboard, and capture each tab at the
browser viewport (the committed set is 1140×782, overview 1140×838; the Streamlit
sidebar documents the data window and honesty notes).
