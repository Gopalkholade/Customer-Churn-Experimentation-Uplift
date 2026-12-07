"""Executive Streamlit dashboard for the churn, experimentation and uplift platform."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
_raw_artifacts = Path(os.environ.get("CHURN_ARTIFACT_DIR", ROOT / "artifacts"))
ARTIFACTS = _raw_artifacts if _raw_artifacts.is_absolute() else (ROOT / _raw_artifacts).resolve()
FALLBACK = Path(__file__).resolve().parent / "data"

st.set_page_config(
    page_title="Churn, Experimentation & Uplift",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _path(relative: str, fallback: str | None = None) -> Path | None:
    candidates = [ARTIFACTS / relative]
    if fallback:
        candidates.append(FALLBACK / fallback)
    # Committed small extracts live flat in dashboard/data; match by basename so the
    # dashboard works on a fresh clone without retraining.
    candidates.append(FALLBACK / Path(relative).name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_json(relative: str, fallback: str | None = None, default: Any = None) -> Any:
    path = _path(relative, fallback)
    if path is None:
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(relative: str, fallback: str | None = None) -> pd.DataFrame | None:
    path = _path(relative, fallback)
    return pd.read_csv(path) if path is not None else None


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


kpis = load_json("analytics/kpis.json", "kpis.json", {}) or {}
training = load_json("training_summary.json", "training_summary.json", {}) or {}
metrics_table = load_csv("metrics/metrics_table.csv", "metrics_table.csv")
importance = load_csv("metrics/feature_importance_catboost.csv", "feature_importance_catboost.csv")
cohort = load_csv("analytics/cohort_retention.csv", "cohort_retention.csv")
funnel = load_csv("analytics/funnel.csv", "funnel.csv")
sizing = load_csv("analytics/ab_sizing.csv", "ab_sizing.csv")
experiment = load_json("analytics/experiment_demo.json", "experiment_demo.json", {}) or {}
uplift = load_json("analytics/uplift_demo.json", "uplift_demo.json", {}) or {}
metadata = load_json("models/feature_metadata.json", "feature_metadata.json", {}) or {}

st.title("Customer Churn, Experimentation & Uplift")
st.caption(
    "REES46 cosmetics event data · point-in-time Spark features · CatBoost + LightGBM + MLflow + SHAP · "
    "DuckDB cohort/funnel analytics · containerised FastAPI"
)

train_metrics = training.get("test_metrics", {})
cat_metrics = train_metrics.get("catboost", {})
lgb_metrics = train_metrics.get("lightgbm", {})

st.sidebar.header("Executive view")
st.sidebar.markdown(
    "**Data window**  \nOct 2019 – Feb 2020  \n\n"
    "**Churn definition**  \nNo purchase in the 30 days after the snapshot, among customers "
    "with a purchase in the prior 60 days."
)
model_choice = st.sidebar.selectbox("Metrics model", ["CatBoost", "LightGBM"])
selected_metrics = cat_metrics if model_choice == "CatBoost" else lgb_metrics
st.sidebar.divider()
st.sidebar.markdown("**Honesty notes**")
st.sidebar.markdown(
    "- Experiment and uplift sections are **synthetic** method validations, not real campaigns.\n"
    "- Cohort and funnel numbers are computed from the real dataset.\n"
    "- Metrics come from the committed pipeline run (see `artifacts/` after training)."
)

tab_overview, tab_model, tab_drivers, tab_retention, tab_experiments = st.tabs(
    ["Overview", "Model performance", "Drivers", "Retention & funnel", "Experiments & uplift"]
)

with tab_overview:
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Events", f"{int(kpis.get('events', 0)):,}" if kpis else "n/a")
    with c2:
        metric_card("Users", f"{int(kpis.get('users', 0)):,}" if kpis else "n/a")
    with c3:
        metric_card("Purchasers", f"{int(kpis.get('purchasers', 0)):,}" if kpis else "n/a")
    with c4:
        metric_card(
            "Test churn rate",
            f"{training.get('churn_rate', {}).get('test', 0):.1%}" if training else "n/a",
        )
    with c5:
        metric_card(
            "ROC-AUC", f"{selected_metrics.get('roc_auc', 0):.3f}" if selected_metrics else "n/a"
        )

    st.divider()
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("What the model is optimising")
        st.markdown(
            "The target is **next-30-day repurchase churn** for recently active buyers. "
            "Every feature is computed strictly before each snapshot; the label window starts at "
            "the snapshot. This prevents future information from leaking into training."
        )
        if training:
            st.info(
                f"Train / valid / test rows: "
                f"{training['rows']['train']:,} / {training['rows']['valid']:,} / "
                f"{training['rows']['test']:,}. "
                f"Test churn rate: {training['churn_rate']['test']:.1%}. "
                f"CatBoost test PR-AUC: {cat_metrics.get('pr_auc', 0):.3f}."
            )
        if metadata.get("label_definition"):
            st.caption(metadata["label_definition"])
    with right:
        st.subheader("Model scorecard")
        if metrics_table is not None:
            display = metrics_table[metrics_table["split"].isin(["valid_tuned", "test_tuned"])][
                [
                    "model",
                    "split",
                    "roc_auc",
                    "pr_auc",
                    "f1",
                    "precision",
                    "recall",
                    "log_loss",
                    "brier",
                ]
            ]
            st.dataframe(
                display.style.format(
                    {
                        "roc_auc": "{:.3f}",
                        "pr_auc": "{:.3f}",
                        "f1": "{:.3f}",
                        "precision": "{:.3f}",
                        "recall": "{:.3f}",
                        "log_loss": "{:.3f}",
                        "brier": "{:.3f}",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Run `python pipelines/train_models.py` to populate model metrics.")

    if _path("metrics/test_predictions.parquet", None):
        predictions_path = _path("metrics/test_predictions.parquet")
        if predictions_path is not None:
            predictions = pd.read_parquet(predictions_path)
            st.subheader("Predicted churn distribution — test snapshots")
            column = "prob_catboost" if "prob_catboost" in predictions else predictions.columns[-1]
            figure = px.histogram(
                predictions,
                x=column,
                color="pred_catboost" if "pred_catboost" in predictions else None,
                nbins=40,
                labels={column: "Churn probability", "pred_catboost": "Predicted churn"},
                color_discrete_sequence=px.colors.sequential.Tealgrn,
            )
            figure.add_vline(
                x=float(training.get("thresholds", {}).get("catboost", 0.5)),
                line_dash="dash",
                line_color="grey",
                annotation_text="tuned threshold",
            )
            st.plotly_chart(figure, width="stretch")

with tab_model:
    st.subheader("Model performance and calibration")
    if selected_metrics:
        cols = st.columns(7)
        for column, key, label in zip(
            cols,
            ["roc_auc", "pr_auc", "f1", "precision", "recall", "log_loss", "brier"],
            ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "Log loss", "Brier"],
            strict=True,
        ):
            with column:
                st.metric(label, f"{selected_metrics.get(key, 0):.3f}")
    plot_cols = st.columns(3)
    for column, prefix, caption in zip(
        plot_cols,
        ["catboost" if model_choice == "CatBoost" else "lightgbm"] * 3,
        ["ROC curve", "Precision–recall", "Calibration"],
        strict=True,
    ):
        suffix = {"ROC curve": "roc", "Precision–recall": "pr", "Calibration": "calibration"}[
            caption
        ]
        image = _path(f"metrics/{prefix}_{suffix}.png")
        with column:
            st.markdown(f"**{caption}**")
            if image is not None:
                st.image(str(image), width="stretch")
            else:
                st.info("Run training to generate this plot.")

    st.divider()
    importance_key = (
        "metrics/feature_importance_catboost.csv"
        if model_choice == "CatBoost"
        else "metrics/feature_importance_lightgbm.csv"
    )
    selected_importance = load_csv(importance_key, Path(importance_key).name)
    importance_title = f"Native feature importance ({model_choice})"
    if selected_importance is None and model_choice == "LightGBM":
        selected_importance = importance
        importance_title = "Native feature importance (CatBoost)"
    if selected_importance is not None:
        st.subheader(importance_title)
        top = selected_importance.head(20).sort_values("importance_share")
        figure = px.bar(
            top,
            x="importance_share",
            y="feature",
            orientation="h",
            color="importance_share",
            color_continuous_scale="Tealgrn",
            labels={"importance_share": "Share of importance", "feature": ""},
        )
        figure.update_layout(coloraxis_showscale=False, height=560)
        st.plotly_chart(figure, width="stretch")

with tab_drivers:
    st.subheader("SHAP global drivers")
    shap_image = _path("shap/shap_global_bar.png")
    if shap_image is not None:
        st.image(str(shap_image), width="stretch")
    shap_csv = load_csv("shap/shap_global_importance.csv", "shap_global_importance.csv")
    if shap_csv is not None:
        st.dataframe(
            shap_csv.head(20).style.format({"mean_abs_shap": "{:.4f}", "share": "{:.2%}"}),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    st.subheader("Individual customer drivers")
    examples = metadata.get("example_customers", []) if metadata else []
    if examples:
        labels = [f"{item['case']} (user {item['user_id']})" for item in examples]
        selected = st.selectbox("Example customer", labels)
        item = examples[labels.index(selected)]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Predicted churn", f"{item['churn_probability']:.1%}")
        with c2:
            st.metric("Actual churn", "Yes" if item["actual_churn"] else "No")
        with c3:
            st.metric("Snapshot", item["snapshot_date"])
        drivers = pd.DataFrame(item["drivers"])
        figure = px.bar(
            drivers.sort_values("shap_value"),
            x="shap_value",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={
                "increases_churn": "#d1495b",
                "decreases_churn": "#00798c",
            },
            labels={"shap_value": "SHAP contribution (log-odds)", "feature": ""},
        )
        figure.update_layout(height=420)
        st.plotly_chart(figure, width="stretch")
        waterfall = _path(f"shap/shap_waterfall_{item['case']}.png")
        if waterfall is not None:
            st.image(str(waterfall), width="stretch")
    else:
        st.info("Run training to generate individual SHAP explanations.")

with tab_retention:
    st.subheader("Cohort retention — real purchase cohorts")
    if cohort is not None and not cohort.empty:
        pivot = cohort.pivot_table(
            index="cohort_month", columns="month_offset", values="retention_rate", aggfunc="first"
        )
        figure = px.imshow(
            pivot,
            text_auto=".0%",
            aspect="auto",
            color_continuous_scale="Tealgrn",
            labels={"x": "Months since first purchase", "y": "Cohort", "color": "Retention"},
        )
        figure.update_layout(height=380)
        st.plotly_chart(figure, width="stretch")
        st.caption("Retention = share of a first-purchase cohort buying again in month N.")
    else:
        st.info("Run `python -m analytics.report` with ingested events to populate cohorts.")

    st.divider()
    st.subheader("Session funnel — real events")
    if funnel is not None and not funnel.empty:
        figure = go.Figure(
            go.Funnel(
                y=funnel["step"],
                x=funnel["sessions"],
                textinfo="value+percent initial",
                marker={"color": ["#264653", "#2a9d8f", "#e9c46a"]},
            )
        )
        figure.update_layout(height=360)
        st.plotly_chart(figure, width="stretch")
        st.dataframe(funnel, hide_index=True, width="stretch")
        st.caption("A session is counted at a step only if it reached every prior step.")
    else:
        st.info("Run analytics SQL on ingested events to populate the funnel.")

with tab_experiments:
    st.subheader("A/B test sizing (planning scenarios)")
    st.caption("Two-sided two-proportion z-test, alpha=0.05, power=0.80. Inputs are assumptions.")
    if sizing is not None:
        st.dataframe(
            sizing[
                [
                    "experiment",
                    "baseline_rate",
                    "mde_absolute",
                    "n_total",
                    "expected_runtime_days",
                ]
            ].style.format(
                {
                    "baseline_rate": "{:.1%}",
                    "mde_absolute": "{:.1%}",
                    "expected_runtime_days": "{:.1f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    st.subheader("Synthetic experiment validation")
    st.warning(experiment.get("warning", "Synthetic method-check data."))
    if experiment:
        conversion = experiment["conversion_test"]
        spend = experiment["spend_welch_t_test"]
        cuped = experiment["cuped"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Conversion lift", f"{conversion['absolute_lift']:+.3%}")
        with c2:
            st.metric("Conversion p-value", f"{conversion['p_value']:.4f}")
        with c3:
            st.metric("CUPED variance reduction", f"{cuped['variance_reduction']:.1%}")
        with c4:
            st.metric("CUPED adjusted effect", f"{cuped['adjusted_effect']:.2f}")
        st.markdown(
            f"- Raw spend difference: **{spend['difference']:.2f}** "
            f"(95% CI {spend['ci_low']:.2f} to {spend['ci_high']:.2f}).\n"
            f"- CUPED theta: **{cuped['theta']:.3f}**, adjusted 95% CI "
            f"{cuped['adjusted_ci_low']:.2f} to {cuped['adjusted_ci_high']:.2f}.\n"
            f"- Holm-adjusted multiple-testing p-values: "
            f"{', '.join(f'{p:.4f}' for p in experiment['multiple_testing']['adjusted_p_values'])}."
        )

    st.divider()
    st.subheader("Optional uplift demo (synthetic)")
    st.warning(uplift.get("warning", "Synthetic heterogeneous-treatment demo."))
    if uplift:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Qini coefficient", f"{uplift['qini_coefficient']:.3f}")
        with c2:
            st.metric(
                "Top-20% incremental lift",
                f"{uplift['targeted_top_20pct']['incremental_lift']:+.3%}",
            )
        with c3:
            st.metric(
                "Overall incremental lift",
                f"{uplift['targeted_top_20pct']['overall_incremental_lift']:+.3%}",
            )
        curve = pd.DataFrame(
            {
                "population_fraction": uplift["curve"]["population_fraction"],
                "incremental_conversions": uplift["curve"]["incremental_conversions"],
            }
        )
        figure = px.line(
            curve,
            x="population_fraction",
            y="incremental_conversions",
            labels={
                "population_fraction": "Share of population targeted",
                "incremental_conversions": "Cumulative incremental conversions",
            },
        )
        figure.update_layout(height=360)
        st.plotly_chart(figure, width="stretch")

st.divider()
interpretation = _path("analytics/interpretation.md", "interpretation.md")
if interpretation is not None:
    with st.expander("Read the full analytics interpretation"):
        st.markdown(interpretation.read_text(encoding="utf-8"))

st.caption(
    "Reproduce: `python pipelines/ingest.py` → `python pipelines/build_features.py` → "
    "`python pipelines/train_models.py` → `python -m analytics.report` → `streamlit run dashboard/streamlit_app.py`"
)
