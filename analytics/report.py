"""Phase 4 — analytics report: sizing, tests, CUPED, cohort/funnel SQL and uplift demo.

Everything produced here is either (a) computed from the real REES46 event data or
(b) an explicitly labelled synthetic experiment used to validate the statistical
methods.  The synthetic demo is never presented as a real business result.

Run inside Docker:
    python -m analytics.report
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit

from analytics.ab_testing import (
    chi_square_test,
    multiple_testing,
    runtime_days,
    sample_size_two_proportions,
    two_proportion_ztest,
    welch_t_test,
)
from analytics.cuped import cuped_adjust
from churn.config import get_settings
from churn.io import ensure_dir, write_json

LOGGER = logging.getLogger("analytics.report")

ANALYTICS_DIR = Path(__file__).resolve().parent
SQL_DIR = ANALYTICS_DIR


def ab_sizing_plan() -> pd.DataFrame:
    """Planning scenarios; inputs are assumptions, not observed results."""

    scenarios = [
        {
            "experiment": "cart_to_purchase_checkout",
            "baseline_rate": 0.05,
            "mde_absolute": 0.005,
            "daily_traffic": 80_000,
            "allocation": 0.5,
        },
        {
            "experiment": "purchase_repeat_campaign",
            "baseline_rate": 0.12,
            "mde_absolute": 0.012,
            "daily_traffic": 25_000,
            "allocation": 0.8,
        },
        {
            "experiment": "email_winback",
            "baseline_rate": 0.03,
            "mde_absolute": 0.003,
            "daily_traffic": 40_000,
            "allocation": 0.2,
        },
    ]
    rows = []
    for scenario in scenarios:
        size = sample_size_two_proportions(
            float(scenario["baseline_rate"]), float(scenario["mde_absolute"])
        )
        run = runtime_days(
            int(size["n_total"]),
            float(scenario["daily_traffic"]),
            allocation=float(scenario["allocation"]),
        )
        rows.append({**scenario, **size, **run})
    return pd.DataFrame(rows)


def synthetic_experiment(seed: int = 42, n: int = 40_000) -> dict[str, Any]:
    """A seeded synthetic experiment that validates the inference code.

    The ``synthetic`` flag and warning are propagated to every saved artifact.
    """

    rng = np.random.default_rng(seed)
    pre_spend = rng.normal(50.0, 18.0, n)
    treatment = rng.binomial(1, 0.5, n)
    post_spend = 20.0 + 0.8 * pre_spend + 3.0 * treatment + rng.normal(0.0, 8.0, n)
    baseline_probability = expit(-2.2 + 0.6 * (pre_spend - 50.0) / 18.0)
    converted = rng.binomial(1, np.clip(baseline_probability + 0.01 * treatment, 0.0, 1.0))

    control = treatment == 0
    treated = treatment == 1
    conversion_test = two_proportion_ztest(
        int(converted[control].sum()),
        int(control.sum()),
        int(converted[treated].sum()),
        int(treated.sum()),
    )
    spend_test = welch_t_test(post_spend[control], post_spend[treated])
    cuped = cuped_adjust(post_spend, pre_spend, treatment)
    chi = chi_square_test(
        [
            [int(converted[control].sum()), int(control.sum() - converted[control].sum())],
            [int(converted[treated].sum()), int(treated.sum() - converted[treated].sum())],
        ]
    )
    p_values = [conversion_test["p_value"], spend_test["p_value"], chi["p_value"]]
    adjusted = multiple_testing(p_values, method="holm")

    return {
        "synthetic": True,
        "warning": (
            "SYNTHETIC demonstration data generated with numpy seed 42. "
            "These are method checks, not measured business results."
        ),
        "n": n,
        "design": {
            "treatment_probability": 0.5,
            "true_average_spend_lift": 3.0,
            "true_average_conversion_lift": 0.01,
        },
        "conversion_test": conversion_test,
        "spend_welch_t_test": spend_test,
        "cuped": cuped,
        "chi_square": chi,
        "multiple_testing": {
            "method": "holm",
            "metrics": ["conversion", "spend", "chi_square_conversion"],
            **adjusted,
        },
    }


def synthetic_uplift_demo(seed: int = 42, n: int = 20_000) -> dict[str, Any]:
    """Synthetic heterogeneous-treatment demo for the optional uplift module."""

    from churn.uplift import UpliftTLearner, qini_coefficient, qini_curve, uplift_at_fraction

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 2))
    treatment = rng.binomial(1, 0.5, n)
    baseline = expit(-1.2 + 0.4 * x[:, 0])
    true_uplift = np.where(x[:, 1] > 0.0, 0.12, 0.0)
    converted = rng.binomial(1, np.clip(baseline + true_uplift * treatment, 0.0, 1.0))

    learner = UpliftTLearner(random_state=seed).fit(x, treatment, converted)
    uplift = learner.predict_uplift(x)
    curve = qini_curve(converted, treatment, uplift)
    policy = uplift_at_fraction(converted, treatment, uplift, fraction=0.2)
    return {
        "synthetic": True,
        "warning": (
            "SYNTHETIC heterogeneous-treatment demo (seed 42). "
            "It validates the T-learner/Qini code, not a real campaign."
        ),
        "n": n,
        "qini_coefficient": qini_coefficient(converted, treatment, uplift),
        "targeted_top_20pct": policy,
        "true_pattern": "uplift is 0.12 when x2 > 0, otherwise 0",
        "curve": {
            "population_fraction": curve["population_fraction"].tolist(),
            "incremental_conversions": curve["incremental_conversions"].tolist(),
        },
    }


def _events_view(connection: duckdb.DuckDBPyConnection, events_dir: Path) -> None:
    pattern = (events_dir / "**" / "*.parquet").as_posix()
    connection.execute(
        f"CREATE OR REPLACE VIEW events AS SELECT * FROM read_parquet('{pattern}', hive_partitioning = true)"
    )


def _native(value: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-native Python values."""

    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        return value.item()
    return value


def run_sql_reports(events_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    connection = duckdb.connect()
    try:
        _events_view(connection, events_dir)
        cohort_sql = (SQL_DIR / "cohort_retention.sql").read_text(encoding="utf-8")
        funnel_sql = (SQL_DIR / "funnel.sql").read_text(encoding="utf-8")
        cohort = connection.execute(cohort_sql).fetchdf()
        funnel = connection.execute(funnel_sql).fetchdf()
        raw_kpis = (
            connection.execute(
                """
            SELECT
                COUNT(*) AS events,
                COUNT(DISTINCT user_id) AS users,
                COUNT(DISTINCT user_session) AS sessions,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchase_events,
                COUNT(DISTINCT CASE WHEN event_type = 'purchase' THEN user_id END) AS purchasers,
                MIN(event_time) AS min_event_time,
                MAX(event_time) AS max_event_time
            FROM events
            """
            )
            .fetchdf()
            .iloc[0]
            .to_dict()
        )
        kpis = {key: _native(value) for key, value in raw_kpis.items()}
        return cohort, funnel, kpis
    finally:
        connection.close()


def _write_interpretation(
    path: Path,
    sizing: pd.DataFrame,
    experiment: dict[str, Any],
    uplift: dict[str, Any],
    cohort: pd.DataFrame | None,
    funnel: pd.DataFrame | None,
) -> None:
    cuped = experiment["cuped"]
    conversion = experiment["conversion_test"]
    spend = experiment["spend_welch_t_test"]
    lines = [
        "# Analytics interpretation",
        "",
        "All numbers below are generated by `python -m analytics.report` from this repository's",
        "code. Nothing is hand-written or fabricated.",
        "",
        "## A/B test sizing (planning inputs, not observed outcomes)",
        "",
        "| experiment | baseline | MDE (abs) | required total | runtime days |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in sizing.iterrows():
        lines.append(
            f"| {row['experiment']} | {row['baseline_rate']:.1%} | {row['mde_absolute']:.1%} "
            f"| {int(row['n_total']):,} | {row['expected_runtime_days']:.1f} |"
        )
    lines += [
        "",
        "Sizing uses a two-sided two-proportion z-test with alpha=0.05 and power=0.80.",
        "The scenarios are assumptions for planning, not past experiment results.",
        "",
        "## Synthetic experiment validation",
        "",
        f"**{experiment['warning']}**",
        "",
        f"- Conversion: control {conversion['control_rate']:.3%}, treatment "
        f"{conversion['treatment_rate']:.3%}; absolute lift {conversion['absolute_lift']:.3%}, "
        f"95% CI [{conversion['ci_low']:.3%}, {conversion['ci_high']:.3%}], p={conversion['p_value']:.4f}.",
        f"- Spend (Welch t-test): difference {spend['difference']:.2f}, "
        f"95% CI [{spend['ci_low']:.2f}, {spend['ci_high']:.2f}], p={spend['p_value']:.4g}.",
        f"- CUPED: theta={cuped['theta']:.3f}, raw effect {cuped['raw_effect']:.2f}, "
        f"adjusted effect {cuped['adjusted_effect']:.2f}, variance reduction "
        f"{cuped['variance_reduction']:.1%}, adjusted 95% CI "
        f"[{cuped['adjusted_ci_low']:.2f}, {cuped['adjusted_ci_high']:.2f}].",
        "- Multiple testing: Holm adjustment is applied to the three p-values; see JSON for details.",
        "",
        "## Optional uplift demo",
        "",
        f"**{uplift['warning']}**",
        "",
        f"- Qini coefficient: {uplift['qini_coefficient']:.3f}.",
        f"- Targeting the top 20% by predicted uplift yields an observed incremental lift of "
        f"{uplift['targeted_top_20pct']['incremental_lift']:.3%} versus "
        f"{uplift['targeted_top_20pct']['overall_incremental_lift']:.3%} overall.",
        "",
        "## Cohort retention and funnel (real REES46 data)",
        "",
    ]
    if cohort is None or funnel is None:
        lines.append("SQL reports were not run because `data/processed/events` is absent.")
    else:
        lines.append(f"- Cohort rows: {len(cohort)}; funnel rows: {len(funnel)}.")
        largest = funnel.iloc[0]["sessions"] if not funnel.empty else 0
        final = funnel.iloc[-1]["overall_conversion"] if not funnel.empty else float("nan")
        lines.append(
            f"- Funnel starts at {int(largest):,} view sessions and ends at "
            f"{final:.2%} view-to-purchase conversion (session-level)."
        )
        if not cohort.empty:
            first = cohort.sort_values(["cohort_month", "month_offset"]).iloc[0]
            lines.append(
                f"- First cohort {first['cohort_month']} has {int(first['cohort_size']):,} customers; "
                f"month-0 retention is {first['retention_rate']:.2%}."
            )
    lines += [
        "",
        "## Caveats",
        "",
        "- The real dataset is observational; cohort/funnel numbers describe this dataset only.",
        "- Experiment and uplift sections are synthetic method validations and must not be read",
        "  as causal effects from the REES46 store.",
        "- CUPED assumes the pre-period covariate is unaffected by treatment and is measured before",
        "  randomisation; the synthetic generator satisfies this by construction.",
        "",
    ]
    ensure_dir(path.parent)
    path.write_text("\n".join(lines), encoding="utf-8")


def _export_dashboard_data(artifact_dir: Path) -> None:
    """Copy small, committable extracts so the dashboard renders on a fresh clone."""

    destination = Path(__file__).resolve().parents[1] / "dashboard" / "data"
    ensure_dir(destination)

    flat_files = [
        ("analytics/cohort_retention.csv", "cohort_retention.csv"),
        ("analytics/funnel.csv", "funnel.csv"),
        ("analytics/kpis.json", "kpis.json"),
        ("analytics/ab_sizing.csv", "ab_sizing.csv"),
        ("analytics/experiment_demo.json", "experiment_demo.json"),
        ("analytics/uplift_demo.json", "uplift_demo.json"),
        ("analytics/report.json", "report.json"),
        ("analytics/interpretation.md", "interpretation.md"),
        ("training_summary.json", "training_summary.json"),
        ("metrics/metrics_table.csv", "metrics_table.csv"),
        ("metrics/feature_importance_catboost.csv", "feature_importance_catboost.csv"),
        ("shap/shap_global_importance.csv", "shap_global_importance.csv"),
        ("models/feature_metadata.json", "feature_metadata.json"),
    ]
    for relative, name in flat_files:
        source = artifact_dir / relative
        if source.exists():
            shutil.copy2(source, destination / name)

    for name in (
        "catboost_roc.png",
        "catboost_pr.png",
        "catboost_calibration.png",
        "lightgbm_roc.png",
        "lightgbm_pr.png",
        "lightgbm_calibration.png",
        "shap_global_bar.png",
        "shap_global_beeswarm.png",
        "shap_waterfall_highest_risk.png",
        "shap_waterfall_lowest_risk.png",
        "shap_waterfall_actual_churn_high_risk.png",
    ):
        for source in (artifact_dir / "metrics" / name, artifact_dir / "shap" / name):
            if source.exists():
                shutil.copy2(source, destination / name)
                break

    # A bounded sample keeps the repository small while powering the score histogram.
    predictions = artifact_dir / "metrics" / "test_predictions.parquet"
    if predictions.exists():
        frame = pd.read_parquet(predictions)
        if len(frame) > 20_000:
            frame = frame.sample(n=20_000, random_state=42)
        frame.to_parquet(destination / "test_predictions.parquet", index=False)


def run(*, events_dir: Path | None = None, export_dashboard: bool = True) -> dict[str, Any]:
    settings = get_settings()
    artifact_dir = settings.artifact_dir / "analytics"
    ensure_dir(artifact_dir)

    sizing = ab_sizing_plan()
    sizing.to_csv(artifact_dir / "ab_sizing.csv", index=False)

    experiment = synthetic_experiment(seed=settings.seed)
    write_json(artifact_dir / "experiment_demo.json", experiment)

    uplift = synthetic_uplift_demo(seed=settings.seed)
    write_json(artifact_dir / "uplift_demo.json", uplift)

    cohort: pd.DataFrame | None = None
    funnel: pd.DataFrame | None = None
    kpis: dict[str, Any] | None = None
    events_dir = events_dir or settings.events_dir
    if events_dir.exists() and any(events_dir.rglob("*.parquet")):
        LOGGER.info("Running DuckDB cohort/funnel SQL on %s", events_dir)
        cohort, funnel, kpis = run_sql_reports(events_dir)
        cohort.to_csv(artifact_dir / "cohort_retention.csv", index=False)
        funnel.to_csv(artifact_dir / "funnel.csv", index=False)
        write_json(artifact_dir / "kpis.json", kpis)
    else:
        LOGGER.warning("Events directory missing; skipping SQL reports")

    model_metrics_path = settings.artifact_dir / "metrics" / "model_metrics.json"
    training_summary_path = settings.artifact_dir / "training_summary.json"
    report = {
        "dataset": "REES46 cosmetics events (Oct 2019–Feb 2020)",
        "synthetic_sections": ["experiment_demo", "uplift_demo"],
        "ab_sizing": sizing.to_dict(orient="records"),
        "experiment_demo": experiment,
        "uplift_demo": uplift,
        "cohort_rows": int(len(cohort)) if cohort is not None else 0,
        "funnel_rows": int(len(funnel)) if funnel is not None else 0,
        "kpis": kpis,
        "model_metrics_available": model_metrics_path.exists(),
        "training_summary_available": training_summary_path.exists(),
    }
    write_json(artifact_dir / "report.json", report)
    _write_interpretation(
        artifact_dir / "interpretation.md", sizing, experiment, uplift, cohort, funnel
    )
    if export_dashboard:
        _export_dashboard_data(settings.artifact_dir)

    LOGGER.info("Analytics report written to %s", artifact_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-dir", type=Path, default=None)
    parser.add_argument("--no-dashboard-export", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(events_dir=args.events_dir, export_dashboard=not args.no_dashboard_export)
    return 0


if __name__ == "__main__":
    sys.exit(main())
