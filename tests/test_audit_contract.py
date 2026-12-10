"""
Contract tests for the audited results layer.

These tests do not retrain models. They protect the honest-reporting contract:
the numbers shown in README/app must match the saved audit artifacts, the
numerator/denominator must be present, and unsupported claims must stay flagged.

Run:
    py -3.12 -m pytest tests -q
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs" / "audit"
OUT = ROOT / "outputs"
INFLOW_CSV = ROOT / "BattLeDIM-master" / "2019_SCADA_Flows.csv"

requires_battledim = pytest.mark.skipif(
    not INFLOW_CSV.exists(),
    reason="BattLeDIM L-TOWN CSVs are not bundled; see README for download",
)


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    path = AUDIT / "metrics.csv"
    assert path.exists(), "run `py -3.12 src/results_audit.py` first"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = AUDIT / "results_manifest.json"
    assert path.exists(), "run `py -3.12 src/results_audit.py` first"
    return json.loads(path.read_text(encoding="utf-8"))


def _value(metrics: pd.DataFrame, model: str, metric: str) -> float:
    row = metrics[(metrics["model"] == model) & (metrics["metric"] == metric)]
    assert len(row) == 1, f"expected exactly one row for {model}/{metric}"
    return float(row["value"].iloc[0])


def test_manifest_protocol(manifest):
    assert manifest["protocol"]["n_test_leaks"] == 19
    assert manifest["protocol"]["candidate_pipes"] == 905
    assert "unverified" in manifest["protocol"]["blind_test_status"].lower()


def test_dual_channel_counts(metrics):
    # The honest headline: 18/19 within 7 days, 7/19 within 24 hours.
    assert _value(metrics, "Dual-Channel", "recall@7d") == pytest.approx(18 / 19, abs=1e-4)
    assert _value(metrics, "Dual-Channel", "recall@24h") == pytest.approx(7 / 19, abs=1e-4)
    assert _value(metrics, "Dual-Channel", "recall@6h") == pytest.approx(2 / 19, abs=1e-4)
    assert _value(metrics, "Dual-Channel", "precision@7d") == pytest.approx(18 / 57, abs=1e-4)


def test_every_proportion_has_ci(metrics):
    props = metrics[metrics["metric"].str.startswith(("recall@", "precision@", "top1_accuracy"))]
    assert len(props) > 0
    assert props["ci95_low"].notna().all()
    assert props["ci95_high"].notna().all()
    assert (props["ci95_low"] <= props["value"]).all()
    assert (props["value"] <= props["ci95_high"]).all()


def test_localization_has_bootstrap_ci(metrics):
    med = metrics[(metrics["section"] == "localization") & (metrics["metric"] == "median_error")]
    assert len(med) >= 5
    assert med["ci95_low"].notna().all()
    assert med["ci95_high"].notna().all()
    assert (med["ci95_low"] <= med["value"]).all()
    assert (med["value"] <= med["ci95_high"]).all()


def test_stronger_baselines_exist(metrics):
    models = set(metrics["model"])
    assert "Nearest pressure sensor (oracle)" in models
    assert "Graph-nearest sensor (oracle)" in models
    assert any(m.startswith("Top-5 pressure-drop centroid") for m in models)
    assert "Random candidate (exact)" in models
    text = " ".join(
        metrics[["protocol", "notes"]].fillna("").astype(str).agg(" ".join, axis=1)
    ).lower()
    assert "oracle-timed" in text
    assert "deployable baseline" not in text


def test_loss_estimator_artifact_is_reproducible():
    summary = pd.read_csv(AUDIT / "loss_estimator_metrics.csv")
    assert len(summary) == 1, "one selected loss estimator row"
    s = summary.iloc[0]
    daily = pd.read_csv(AUDIT / "loss_estimator_2019.csv", parse_dates=["date"])
    assert len(daily) == 365
    assert set(daily.columns) >= {"date", "actual_m3_h", "pred_m3_h", "residual_m3_h"}
    assert daily["pred_m3_h"].sum() * 24.0 == pytest.approx(s["annual_pred_m3"], rel=1e-6)
    assert daily["residual_m3_h"].mean() == pytest.approx(s["bias_m3_h"], abs=1e-4)
    assert daily["residual_m3_h"].abs().mean() == pytest.approx(s["mae_m3_h"], abs=1e-4)
    assert s["annual_actual_m3"] == pytest.approx(653942.3, abs=1.0)

    candidates = pd.read_csv(AUDIT / "loss_estimator_candidates.csv")
    selected = candidates[candidates["selected"]]
    assert len(selected) == 1
    assert selected.iloc[0]["candidate"] == s["selected_model"]
    assert selected.iloc[0]["h2_mae_m3_h"] == pytest.approx(s["h2_mae_m3_h"], abs=1e-6)


def test_loss_selected_row_matches_metrics(metrics):
    s = pd.read_csv(AUDIT / "loss_estimator_metrics.csv").iloc[0]
    model = f"Night-flow Huber ({s['selected_model']})"
    assert _value(metrics, model, "daily_MAE") == pytest.approx(s["mae_m3_h"], abs=1e-3)
    assert _value(metrics, model, "annual_error_pct") == pytest.approx(s["annual_error_pct"], abs=1e-3)


@requires_battledim
def test_loss_ratio_denominator_is_network_inflow(metrics, manifest):
    """Guard the unit bug: ratio must be leakage / (p227+p235) inflow, not SCADA demand."""
    flows = pd.read_csv(
        ROOT / "BattLeDIM-master" / "2019_SCADA_Flows.csv",
        sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp",
        low_memory=False,
    )
    annual_inflow = float(flows[["p227", "p235"]].sum(axis=1).mean() * 8760.0)
    assert manifest["protocol"]["annual_inflow_m3"] == pytest.approx(annual_inflow, rel=1e-6)

    s = pd.read_csv(AUDIT / "loss_estimator_metrics.csv").iloc[0]
    actual_ratio = 100.0 * s["annual_actual_m3"] / annual_inflow
    pred_ratio = 100.0 * s["annual_pred_m3"] / annual_inflow
    model = f"Night-flow Huber ({s['selected_model']})"
    assert _value(metrics, model, "loss_ratio_actual") == pytest.approx(actual_ratio, abs=1e-3)
    assert _value(metrics, model, "loss_ratio_predicted") == pytest.approx(pred_ratio, abs=1e-3)
    assert manifest["key_results"]["loss"]["actual_loss_ratio_pct"] == pytest.approx(actual_ratio, abs=1e-3)

    # Physical sanity: tens of percent, and definitely not the old 0.42% bug.
    assert 20.0 < actual_ratio < 40.0
    assert 20.0 < pred_ratio < 40.0


def test_loss_headline_is_physical_and_seasonal_rejected():
    candidates = pd.read_csv(AUDIT / "loss_estimator_candidates.csv")
    selected = candidates[candidates["selected"]]
    assert len(selected) == 1
    sel = selected.iloc[0]
    assert sel["family"] == "physical"
    assert sel["candidate"] == "flow"
    assert "sin_doy" not in sel["features"] and "season" not in sel["features"]

    seasonal = candidates[candidates["candidate"] == "flow+season"].iloc[0]
    assert not bool(seasonal["selectable"])

    summary = pd.read_csv(AUDIT / "loss_estimator_metrics.csv").iloc[0]
    assert bool(summary["seasonal_rejected"])
    assert bool(summary["protocol_amendment"])


def test_placebo_table_documents_calendar_artifact():
    placebo = pd.read_csv(AUDIT / "loss_estimator_placebo.csv")
    models = set(placebo["model"])
    assert {"flow", "flow+cycle365", "flow+cycle500", "flow+cycle730",
            "season_only", "constant_2018_mean"} <= models
    by_model = placebo.set_index("model")["annual_error_pct"]
    # Non-seasonal long cycles must match/beat the 365-day terms on 2019.
    assert by_model["flow+cycle500"] <= by_model["flow+cycle365"] + 0.5
    assert by_model["flow+cycle730"] <= by_model["flow+cycle365"] + 0.5
    # ...while being far worse on the 2018 H2 selection window.
    h2 = placebo.set_index("model")["h2_mae_m3_h"]
    assert h2["flow+cycle500"] > 2 * h2["flow+cycle365"]
    assert h2["flow+cycle730"] > 2 * h2["flow+cycle365"]


def test_demand_audit_units_and_fixed_profile():
    audit = pd.read_csv(AUDIT / "demand_audit.csv")

    scale_row = audit[(audit["check"] == "unit_calibration")
                      & (audit["year"].astype(str) == "2019")
                      & (audit["metric"] == "scaled_to_balance_ratio")]
    assert len(scale_row) == 1
    # sum(demands) * 0.01 must close the network mass balance.
    assert scale_row["value"].iloc[0] == pytest.approx(1.0, abs=2e-3)

    corr_row = audit[(audit["check"] == "year_invariance")
                     & (audit["metric"] == "correlation_5min")]
    assert len(corr_row) == 1
    # The file is a fixed profile, not independent year-specific metering.
    assert corr_row["value"].iloc[0] > 0.999


def test_demand_balance_is_conditional_and_not_the_headline(manifest):
    d = manifest["key_results"]["demand_audit"]
    assert d["headline_uses_demand"] is False
    assert d["loss_ratio_denominator_uses_demand"] is False
    # A full-day balance is very accurate but is an accounting identity using
    # demand truth, so it is labelled conditional/oracle.
    assert d["full_day_balance_2019"]["annual_error_pct"] < 1.0
    # The classic night balance is biased high by tank refilling.
    assert d["night_balance_2019"]["bias_m3_h"] > 0
    assert d["night_balance_2018"]["bias_m3_h"] > d["night_balance_2019"]["bias_m3_h"] > 0
    assert manifest["key_results"]["loss"]["selected_model"] == "flow"


def test_demand_features_do_not_improve_the_loss_model():
    c = pd.read_csv(AUDIT / "demand_candidates.csv").set_index("model")
    assert {"flow", "flow+demand", "demand_only", "constant_2018_mean"} <= set(c.index)
    # Adding demand must not improve either selection or 2019 accuracy.
    assert c.loc["flow+demand", "h2_mae_m3_h"] >= c.loc["flow", "h2_mae_m3_h"] - 0.01
    assert c.loc["flow+demand", "mae_2019_m3_h"] >= c.loc["flow", "mae_2019_m3_h"] - 0.05
    assert c.loc["demand_only", "h2_mae_m3_h"] > c.loc["flow", "h2_mae_m3_h"]
    assert c.loc["demand_only", "annual_error_pct"] > 30.0


def test_demand_balance_daily_artifact_is_consistent():
    b = pd.read_csv(AUDIT / "demand_balance_daily.csv", parse_dates=["date"])
    assert set(b["mode"].unique()) == {"full", "night"}
    full19 = b[(b["year"] == 2019) & (b["mode"] == "full")]
    assert len(full19) == 365
    recomputed = full19["inflow_m3_h"] - full19["demand_m3_h"]
    # Stored values are rounded to 6 decimals, so allow 1e-5.
    assert (full19["balance_m3_h"] - recomputed).abs().max() < 1e-5
    assert (full19["error_m3_h"] - (recomputed - full19["leak_m3_h"])).abs().max() < 1e-5


def test_random_alarm_baseline_is_reported(manifest):
    modes = pd.read_csv(AUDIT / "detection_operating_modes.csv")
    for col in ("random_recall_24h_mean", "excess_recall_24h",
                "random_p_value_24h", "random_trials"):
        assert col in modes.columns, col
    assert (modes["random_trials"] == 300).all()
    assert modes["random_p_value_24h"].between(0.0, 1.0).all()
    assert (modes["excess_recall_24h"] > 0).all()

    fast = modes[modes["cooldown_h"] == 24].iloc[0]
    base = modes[modes["cooldown_h"] == 120].iloc[0]
    # The random control must be non-trivial, and the honest excess must be
    # smaller than the raw recall gain quoted in the dashboard.
    assert 0.3 < fast["random_recall_24h_mean"] < fast["recall_24h"]
    raw_gain = fast["recall_24h"] - base["recall_24h"]
    assert fast["excess_recall_24h"] < raw_gain

    fm = manifest["key_results"]["fast_mode"]
    assert fm["random_recall_24h_mean"] == pytest.approx(
        fast["random_recall_24h_mean"], abs=1e-6)
    assert fm["random_p_value_24h"] == pytest.approx(
        fast["random_p_value_24h"], abs=1e-6)



def test_legacy_loss_artifact_is_still_traced(metrics):
    vol = pd.read_csv(OUT / "2019_leak_volume_estimation.csv")
    expected_bias = (vol["pred_m3_h"] - vol["actual_m3_h"]).mean()
    expected_mae = (vol["pred_m3_h"] - vol["actual_m3_h"]).abs().mean()
    model = "Legacy saved artifact (superseded)"
    assert _value(metrics, model, "hourly_bias") == pytest.approx(expected_bias, abs=1e-3)
    assert _value(metrics, model, "hourly_MAE") == pytest.approx(expected_mae, abs=1e-3)


def test_operating_modes_form_a_pareto_front(manifest):
    modes = pd.read_csv(AUDIT / "detection_operating_modes.csv")
    assert list(modes["cooldown_h"]) == [6, 12, 24, 48, 72, 120, 168]
    base = modes[modes["cooldown_h"] == 120].iloc[0]
    fast = modes[modes["cooldown_h"] == 24].iloc[0]
    assert fast["recall_24h"] > base["recall_24h"]
    assert fast["precision_7d"] < base["precision_7d"]
    assert fast["recall_7d"] >= base["recall_7d"] - 1e-9
    assert fast["alarms"] > base["alarms"]
    assert modes["recall_24h_ci_low"].notna().all()
    assert modes["precision_7d_ci_low"].notna().all()

    fm = manifest["key_results"]["fast_mode"]
    assert fm["cooldown_h"] == 24
    assert fm["recall_24h"] == pytest.approx(fast["recall_24h"], abs=1e-6)
    assert fm["precision_7d"] == pytest.approx(fast["precision_7d"], abs=1e-6)


def test_unsupported_claims_are_explicit(manifest):
    text = " ".join(manifest["unsupported_dashboard_claims"])
    for token in ("83.3", "549.8", "965.2", "18.92", "17.11"):
        assert token in text


def test_delay_distribution_has_tail(metrics):
    assert _value(metrics, "Dual-Channel", "median_detection_delay") > 24
    assert _value(metrics, "Dual-Channel", "p90_detection_delay") > 100
    assert _value(metrics, "Dual-Channel", "max_detection_delay") > 150
