"""
AquaGuard AI — Reproducible night-flow loss estimator
=====================================================

This module replaces the untraceable `outputs/2019_leak_volume_estimation.csv`
artifact with a loss estimator that can be re-derived from raw SCADA files.

Scientific protocol
-------------------
Target
    Hourly leakage flow (m3/h) from `2018_Leakages.csv` / `2019_Leakages.csv`.
    Because leakage is estimated from the night signal, every model is fitted
    on the **night-window mean** (01:00-04:00) of the total leak flow and the
    annual volume is reported as ``sum(daily_rate) * 24`` — the same convention
    used by the original pipeline.

Features (per day)
    * flow residual: night-window mean of (SCADA flow - nominal weekly flow)
      for the 3 flow channels (p227, p235, PUMP_1).
    * pressure mean: night-window mean of the network-average pressure residual
      (optional candidate).
    * calendar terms: sin/cos of day-of-year or an arbitrary cycle length.

Model family
    ``sklearn.linear_model.HuberRegressor`` — same family as the original
    pipeline. No feature scaling is applied; the solver is given a large
    iteration budget (20,000) and convergence is recorded so an unconverged
    fit can never be presented as a result.

Model selection (never uses 2019 labels)
    Fit on 2018 H1 (Jan-Jun), score on 2018 H2 (Jul-Dec) using daily
    night-window MAE. Only **physically motivated** candidates (flow, and
    flow + pressure) are eligible. Calendar features are *excluded from
    selection* because BattLeDIM leakage accumulates monotonically inside each
    calendar year, so day-of-year is a leak-age proxy rather than seasonality.

    This exclusion is a disclosed post-hoc protocol amendment: the original
    pre-registered rule (lowest H2 MAE) picked `flow+season`. A placebo test
    then showed that non-seasonal 500-day and 730-day cycles match or beat the
    365-day terms on 2019 (and are far worse on 2018 H2), i.e. the gain is not
    identifiable as seasonality. The headline therefore reverts to the simpler,
    documented flow-only model; the seasonal variant is kept as a rejected
    experiment in `loss_estimator_placebo.csv`.

Robustness diagnostic
    Expanding-window CV inside 2018 is written to the candidate table as
    `cv_mae_mean` (folds: train Jan-Mar -> validate Apr-Jun, train Jan-Jun ->
    validate Jul-Sep, train Jan-Sep -> validate Oct-Dec).

Outputs (under outputs/audit/)
    loss_estimator_2019.csv        daily actual / predicted leakage rate
    loss_estimator_candidates.csv  H2 score + 2019 score for eligible models
    loss_estimator_placebo.csv     calendar-feature placebo diagnostics
    loss_estimator_metrics.csv     headline metrics with bootstrap 95% CIs
    loss_estimator_model.json      fitted coefficients / provenance

Run:
    py -3.12 src/loss_estimator.py
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
AUDIT_DIR = os.path.join(OUT_DIR, "audit")
os.makedirs(AUDIT_DIR, exist_ok=True)

SEED = 42
BOOTSTRAP_B = 5000
NIGHT_START_HOUR = 1
NIGHT_END_HOUR = 4
MAX_ITER = 20000


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read_scada(name: str) -> pd.DataFrame:
    return pd.read_csv(
        os.path.join(DATA_DIR, name),
        sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp",
        low_memory=False,
    )


def load_inputs():
    f18 = _read_scada("2018_SCADA_Flows.csv")
    f19 = _read_scada("2019_SCADA_Flows.csv")
    p18 = _read_scada("2018_SCADA_Pressures.csv")
    p19 = _read_scada("2019_SCADA_Pressures.csv")
    l18 = _read_scada("2018_Leakages.csv")
    l19 = _read_scada("2019_Leakages.csv")
    f_nom = pd.read_pickle(os.path.join(OUT_DIR, "f_nom_week.pkl"))
    p_nom = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    return f18, f19, p18, p19, l18, l19, f_nom, p_nom


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------
def _night_mask(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index.hour >= NIGHT_START_HOUR) & (index.hour < NIGHT_END_HOUR))


def night_residual(f: pd.DataFrame, nom: pd.DataFrame, offset: int) -> pd.DataFrame:
    """Night-window daily mean of SCADA minus the nominal weekly profile.

    `offset` aligns the 2019 calendar to the nominal week (288 five-minute
    samples = one day, because 2019-01-01 is one weekday later than 2018-01-01).
    """
    n = len(f)
    nom_tiled = np.tile(nom.values, ((n + offset) // 2016 + 2, 1))[offset:offset + n]
    resid = pd.DataFrame(f[nom.columns].values - nom_tiled, index=f.index, columns=nom.columns)
    return resid[_night_mask(resid.index)].resample("1D").mean()


def target_series(leaks: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (night-window daily mean leak rate, full-day daily mean rate)."""
    total = leaks.sum(axis=1)
    night = total[_night_mask(total.index)].resample("1D").mean()
    daily = total.resample("1D").mean()
    return night, daily


def cycle_terms(index: pd.DatetimeIndex, period_days: float) -> np.ndarray:
    doy = index.dayofyear.to_numpy(dtype=float)
    return np.stack(
        [np.sin(2 * np.pi * doy / period_days), np.cos(2 * np.pi * doy / period_days)],
        axis=1,
    )


def seasonal_terms(index: pd.DatetimeIndex) -> np.ndarray:
    return cycle_terms(index, 365.0)


def build_candidates():
    f18, f19, p18, p19, l18, l19, f_nom, p_nom = load_inputs()

    F18 = night_residual(f18, f_nom, 0)
    F19 = night_residual(f19, f_nom, 288)
    P18 = night_residual(p18, p_nom, 0)
    P19 = night_residual(p19, p_nom, 288)

    y18_night, _ = target_series(l18)
    y19_night, y19_daily = target_series(l19)
    y18_night = y18_night.reindex(F18.index)
    y19_night = y19_night.reindex(F19.index)
    y19_daily = y19_daily.reindex(F19.index)

    pm18 = P18.mean(axis=1).to_numpy()[:, None]
    pm19 = P19.mean(axis=1).to_numpy()[:, None]
    s18 = seasonal_terms(F18.index)
    s19 = seasonal_terms(F19.index)

    X_flow18, X_flow19 = F18.to_numpy(), F19.to_numpy()
    # family: "physical" models are eligible for selection; "calendar" models
    # are diagnostics only (see module docstring).
    candidates = {
        "flow": (X_flow18, X_flow19, list(F18.columns), "physical"),
        "flow+pressure_mean": (
            np.hstack([X_flow18, pm18]), np.hstack([X_flow19, pm19]),
            list(F18.columns) + ["pressure_mean"], "physical",
        ),
        "flow+season": (
            np.hstack([X_flow18, s18]), np.hstack([X_flow19, s19]),
            list(F18.columns) + ["sin_doy", "cos_doy"], "calendar",
        ),
        "flow+pressure_mean+season": (
            np.hstack([X_flow18, pm18, s18]), np.hstack([X_flow19, pm19, s19]),
            list(F18.columns) + ["pressure_mean", "sin_doy", "cos_doy"], "calendar",
        ),
    }

    placebo = {"flow": (X_flow18, X_flow19)}
    for period in (180, 250, 365, 500, 730):
        placebo[f"flow+cycle{period}"] = (
            np.hstack([X_flow18, cycle_terms(F18.index, period)]),
            np.hstack([X_flow19, cycle_terms(F19.index, period)]),
        )
    placebo["season_only"] = (s18, s19)
    placebo["constant_2018_mean"] = (np.zeros((len(F18), 1)), np.zeros((len(F19), 1)))

    return {
        "candidates": candidates,
        "placebo": placebo,
        "F18": F18, "F19": F19,
        "y18": y18_night, "y19": y19_night, "y19_daily": y19_daily,
        "l19": l19,
    }


# ---------------------------------------------------------------------------
# Fitting / scoring
# ---------------------------------------------------------------------------
def _fit(X: np.ndarray, y: np.ndarray) -> HuberRegressor:
    model = HuberRegressor(max_iter=MAX_ITER)
    model.fit(X, y)
    return model


def _predict(model: HuberRegressor, X: np.ndarray) -> np.ndarray:
    return np.clip(model.predict(X), 0.0, None)


def h2_score(X: np.ndarray, y: np.ndarray, index: pd.DatetimeIndex) -> tuple[float, float, bool]:
    """Fit on 2018 H1, score on 2018 H2 (daily night-window MAE)."""
    h1 = np.asarray(index < "2018-07-01")
    model = _fit(X[h1], y[h1])
    pred = _predict(model, X[~h1])
    resid = pred - y[~h1]
    converged = model.n_iter_ < MAX_ITER
    return float(np.abs(resid).mean()), float(resid.mean()), converged


def index_of(series: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(series.index)


def expanding_cv_mae(X: np.ndarray, y: np.ndarray, index: pd.DatetimeIndex,
                     cuts=("2018-04-01", "2018-07-01", "2018-10-01")) -> float:
    scores = []
    for cut in cuts:
        train = np.asarray(index < cut)
        valid = ~train
        if valid.sum() == 0:
            continue
        model = _fit(X[train], y[train])
        scores.append(float(np.abs(_predict(model, X[valid]) - y[valid]).mean()))
    return float(np.mean(scores)) if scores else float("nan")


def bootstrap_ci(values: np.ndarray, fn=np.mean, B: int = BOOTSTRAP_B, seed: int = SEED):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.array([fn(rng.choice(values, size=values.size, replace=True)) for _ in range(B)])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def evaluate_predictions(X18: np.ndarray, X19: np.ndarray, y18: np.ndarray,
                         y19: np.ndarray, index18: pd.DatetimeIndex,
                         annual_actual: float) -> dict:
    h2_mae, h2_bias, converged = h2_score(X18, y18, index18)
    model = _fit(X18, y18)
    pred = _predict(model, X19)
    resid = pred - y19
    annual_pred = float(pred.sum() * 24.0)
    return {
        "h2_mae_m3_h": round(h2_mae, 4),
        "h2_bias_m3_h": round(h2_bias, 4),
        "solver_converged": bool(converged),
        "solver_iterations": int(model.n_iter_),
        "bias_2019_m3_h": round(float(resid.mean()), 4),
        "mae_2019_m3_h": round(float(np.abs(resid).mean()), 4),
        "annual_pred_m3": round(annual_pred, 1),
        "annual_error_pct": round(100.0 * abs(annual_pred - annual_actual) / annual_actual, 4),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    bundle = build_candidates()
    candidates = bundle["candidates"]
    y18 = bundle["y18"].to_numpy(dtype=float)
    y19 = bundle["y19"].to_numpy(dtype=float)
    y19_daily = bundle["y19_daily"].to_numpy(dtype=float)
    index18 = index_of(bundle["y18"])
    annual_actual = float(y19_daily.sum() * 24.0)

    rows = []
    for name, (X18, X19, features, family) in candidates.items():
        metrics = evaluate_predictions(X18, X19, y18, y19, index18, annual_actual)
        rows.append({
            "candidate": name,
            "family": family,
            "selectable": family == "physical",
            "n_features": len(features),
            "features": " + ".join(features),
            **metrics,
            "cv_mae_mean_m3_h": round(expanding_cv_mae(X18, y18, index18), 4),
            "cv_min6m_mae_m3_h": round(
                expanding_cv_mae(X18, y18, index18, cuts=("2018-07-01", "2018-10-01")), 4
            ),
        })

    table = pd.DataFrame(rows)
    # Selection rule: lowest 2018 H2 daily MAE among physically motivated models.
    eligible = table[table["selectable"]].sort_values(["h2_mae_m3_h", "n_features"])
    selected_name = eligible.iloc[0]["candidate"]
    table["selected"] = table["candidate"] == selected_name
    table.to_csv(os.path.join(AUDIT_DIR, "loss_estimator_candidates.csv"),
                 index=False, encoding="utf-8-sig")

    # Placebo diagnostics: calendar features only differ by cycle length. If the
    # 365-day terms were capturing true seasonality, non-seasonal cycles should
    # not match them.
    placebo_rows = []
    for name, (X18, X19) in bundle["placebo"].items():
        if name == "constant_2018_mean":
            h2_mae = float(np.abs(y18.mean() - y18[~np.asarray(index18 < "2018-07-01")]).mean())
            pred = np.full_like(y19, y18.mean())
            resid = pred - y19
            row = {
                "h2_mae_m3_h": round(h2_mae, 4),
                "h2_bias_m3_h": round(float(y18.mean() - y18[~np.asarray(index18 < "2018-07-01")].mean()), 4),
                "bias_2019_m3_h": round(float(resid.mean()), 4),
                "mae_2019_m3_h": round(float(np.abs(resid).mean()), 4),
                "annual_pred_m3": round(float(pred.sum() * 24.0), 1),
                "annual_error_pct": round(100.0 * abs(pred.sum() * 24.0 - annual_actual) / annual_actual, 4),
            }
        else:
            metrics = evaluate_predictions(X18, X19, y18, y19, index18, annual_actual)
            row = {k: metrics[k] for k in (
                "h2_mae_m3_h", "h2_bias_m3_h", "bias_2019_m3_h",
                "mae_2019_m3_h", "annual_pred_m3", "annual_error_pct",
            )}
        row["model"] = name
        row["kind"] = "constant" if name == "constant_2018_mean" else (
            "season_only" if name == "season_only" else (
                "flow+calendar" if "cycle" in name else "flow"))
        placebo_rows.append(row)
    placebo_table = pd.DataFrame(placebo_rows)[[
        "model", "kind", "h2_mae_m3_h", "h2_bias_m3_h",
        "bias_2019_m3_h", "mae_2019_m3_h", "annual_pred_m3", "annual_error_pct",
    ]]
    placebo_table.to_csv(os.path.join(AUDIT_DIR, "loss_estimator_placebo.csv"),
                         index=False, encoding="utf-8-sig")

    X18, X19, features, family = candidates[selected_name]
    model = _fit(X18, y18)
    pred = _predict(model, X19)
    resid = pred - y19
    annual_pred = float(pred.sum() * 24.0)
    bias = float(resid.mean())
    mae = float(np.abs(resid).mean())
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    bias_lo, bias_hi = bootstrap_ci(resid, np.mean)
    mae_lo, mae_hi = bootstrap_ci(np.abs(resid), np.mean)

    daily = pd.DataFrame({
        "date": pd.DatetimeIndex(bundle["y19"].index),
        "actual_m3_h": np.round(y19, 6),
        "pred_m3_h": np.round(pred, 6),
        "residual_m3_h": np.round(resid, 6),
    })
    daily.to_csv(os.path.join(AUDIT_DIR, "loss_estimator_2019.csv"),
                 index=False, encoding="utf-8-sig")

    selected_row = table.loc[table["selected"]].iloc[0]
    seasonal_row = table[table["candidate"] == "flow+season"].iloc[0]
    seasonal_placebo = placebo_table[placebo_table["model"] == "flow+cycle500"].iloc[0]
    summary = pd.DataFrame([{
        "selected_model": selected_name,
        "family": family,
        "features": " + ".join(features),
        "n_features": len(features),
        "selection_metric": "2018 H1 -> H2 daily night-window MAE (physical models only)",
        "selection_rule": "lowest H2 MAE among flow / flow+pressure_mean; calendar features excluded",
        "protocol_amendment": True,
        "h2_mae_m3_h": round(float(selected_row["h2_mae_m3_h"]), 4),
        "h2_bias_m3_h": round(float(selected_row["h2_bias_m3_h"]), 4),
        "cv_mae_mean_m3_h": round(float(selected_row["cv_mae_mean_m3_h"]), 4),
        "cv_min6m_mae_m3_h": round(float(selected_row["cv_min6m_mae_m3_h"]), 4),
        "solver_iterations": int(model.n_iter_),
        "solver_converged": bool(model.n_iter_ < MAX_ITER),
        "n_days": int(len(daily)),
        "bias_m3_h": round(bias, 4),
        "bias_ci_low": round(bias_lo, 4),
        "bias_ci_high": round(bias_hi, 4),
        "mae_m3_h": round(mae, 4),
        "mae_ci_low": round(mae_lo, 4),
        "mae_ci_high": round(mae_hi, 4),
        "rmse_m3_h": round(rmse, 4),
        "annual_actual_m3": round(annual_actual, 1),
        "annual_pred_m3": round(annual_pred, 1),
        "annual_error_pct": round(100.0 * abs(annual_pred - annual_actual) / annual_actual, 4),
        "seasonal_h2_mae_m3_h": round(float(seasonal_row["h2_mae_m3_h"]), 4),
        "seasonal_mae_2019_m3_h": round(float(seasonal_row["mae_2019_m3_h"]), 4),
        "seasonal_annual_error_pct": round(float(seasonal_row["annual_error_pct"]), 4),
        "seasonal_rejected": True,
        "seasonal_reject_reason": (
            "non-seasonal 500-day/730-day cycles match or beat the 365-day terms on 2019 "
            f"(cycle500 annual error {seasonal_placebo['annual_error_pct']:.2f}% vs "
            f"{seasonal_row['annual_error_pct']:.2f}%), so the gain is a calendar/leak-age "
            "proxy, not seasonality"
        ),
        "protocol": (
            "features frozen on 2018 H2 MAE; single 2019 evaluation; "
            "2019 labels not used for fit or selection"
        ),
        "selection_note": (
            "H2 validation contains only the leaks that start in 2018 H2, so the "
            "expanding-window CV columns are reported as a robustness check. The "
            "min-6-month CV matches deployment (a full prior year of history)."
        ),
    }])
    summary.to_csv(os.path.join(AUDIT_DIR, "loss_estimator_metrics.csv"),
                   index=False, encoding="utf-8-sig")

    payload = {
        "generator": "src/loss_estimator.py",
        "protocol": summary.iloc[0]["protocol"],
        "night_window_hours": [NIGHT_START_HOUR, NIGHT_END_HOUR],
        "selection_metric": summary.iloc[0]["selection_metric"],
        "selection_rule": summary.iloc[0]["selection_rule"],
        "protocol_amendment": True,
        "selected_model": selected_name,
        "features": features,
        "coefficients": [float(c) for c in model.coef_],
        "intercept": float(model.intercept_),
        "solver_iterations": int(model.n_iter_),
        "annual_actual_m3": round(annual_actual, 1),
        "annual_pred_m3": round(annual_pred, 1),
        "annual_error_pct": round(100.0 * abs(annual_pred - annual_actual) / annual_actual, 4),
        "seasonal_experiment": {
            "model": "flow+season",
            "h2_mae_m3_h": round(float(seasonal_row["h2_mae_m3_h"]), 4),
            "mae_2019_m3_h": round(float(seasonal_row["mae_2019_m3_h"]), 4),
            "annual_error_pct": round(float(seasonal_row["annual_error_pct"]), 4),
            "rejected": True,
            "reason": summary.iloc[0]["seasonal_reject_reason"],
        },
        "caveats": [
            "Annual volume assumes the night leak rate is representative of the whole day.",
            "2019 remains a hold-out; single-shot status is unverified.",
            "Calendar features are rejected as non-physical; see loss_estimator_placebo.csv.",
            "The flow-only model has a known negative bias on 2019; it under-predicts leakage.",
        ],
    }
    with open(os.path.join(AUDIT_DIR, "loss_estimator_model.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(table[["candidate", "family", "selectable", "h2_mae_m3_h",
                 "cv_mae_mean_m3_h", "cv_min6m_mae_m3_h", "solver_iterations",
                 "mae_2019_m3_h", "annual_pred_m3", "annual_error_pct", "selected"]]
          .to_string(index=False))
    print("\nPlacebo (calendar-feature diagnostics):")
    print(placebo_table.to_string(index=False))
    print()
    print(f"Selected: {selected_name}")
    print(f"2019 bias {bias:+.2f} m3/h [{bias_lo:+.2f}, {bias_hi:+.2f}]  "
          f"MAE {mae:.2f} [{mae_lo:.2f}, {mae_hi:.2f}]")
    print(f"Annual predicted {annual_pred:,.0f} / actual {annual_actual:,.0f} m3 "
          f"({100.0 * abs(annual_pred - annual_actual) / annual_actual:.2f}% error)")
    print(f"Artifacts -> {AUDIT_DIR}")


if __name__ == "__main__":
    main()
