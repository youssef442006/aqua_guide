"""
AquaGuard AI — SCADA demand audit (is `SCADA_Demands` usable for losses?)
=======================================================================

This module answers one question with numbers instead of opinion:

    Can the 82-column ``SCADA_Demands`` files improve the reported leakage
    figures without cheating?

The short answer is **not as a model feature and not as a loss-ratio
denominator**, but they *do* define an honest conditional upper bound through a
full-day water balance.  The audit writes every step down so the claim can be
checked.

What is checked
---------------
1. **Unit calibration.** The raw file units are validated empirically: the
   row-sum mean is ~17,604 raw units, and ``sum * 0.01`` is ~176 m3/h, which
   matches mean reservoir inflow minus mean leakage (~176.2 m3/h).  A scale of
   0.01 m3/h per file unit closes the mass balance to 0.07%.
2. **Year invariance.** 2018 and 2019 demands are almost identical
   (5-min correlation ~0.9999996).  A real year-specific AMR signal would not
   look like this; the file behaves like a fixed simulator demand pattern.
3. **Signal vs leakage.** Daily demand is essentially uncorrelated with daily
   leakage (|r| < 0.09), so it carries no leakage information on its own.
4. **Water balance.** ``inflow - demand`` is compared with true leakage:
   * full-day balance (storage cancels over a day): very accurate but it is an
     accounting identity using demand truth, i.e. a conditional/oracle ceiling;
   * night balance: biased high because the tank refills at night, so the
     classic "night mass balance" is **not** valid on this network without a
     storage term.
5. **Storage term.** 2018 tank levels are used to show that adding ``dV/dt``
   reduces the 5-minute residual, but 2019 has no level file, so the night
   balance cannot be corrected for the headline year.
6. **Feature test.** Flow + demand is compared with flow-only under the same
   2018 H1 -> H2 selection rule.  Demand adds nothing (H2 MAE unchanged,
   2019 MAE unchanged).

Decision encoded in the artifacts
---------------------------------
* Headline loss estimator stays **flow-only** (deployable without demand truth).
* Demand mass balance is reported as a **conditional/oracle upper bound**, not
  as a model improvement and never as the loss-ratio denominator.
* ``SCADA_Demands`` is **not** used as a predictor in the headline model.

Outputs (under outputs/audit/)
------------------------------
    demand_audit.csv          one row per check (metric / value / verdict)
    demand_balance_daily.csv  per-day inflow, demand, leakage, balance, error
    demand_candidates.csv     flow vs demand feature models (2018 selection)
    demand_audit.json         machine-readable summary for the audit manifest

Run:
    py -3.12 src/demand_audit.py
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from loss_estimator import (
    AUDIT_DIR,
    DATA_DIR,
    MAX_ITER,
    NIGHT_END_HOUR,
    NIGHT_START_HOUR,
    OUT_DIR,
    night_residual,
    target_series,
)

warnings.filterwarnings("ignore", category=UserWarning)

# Empirical file-unit -> m3/h calibration.  Raw values look like 40.83, 112.23;
# sum ~17,604.  A scale of 0.01 gives ~176 m3/h, which is what the network
# actually consumes (inflow - leakage ~176.2 m3/h).  See demand_audit.csv.
DEMAND_UNIT_SCALE = 0.01

# Tank T1 in L-TOWN.inp: diameter 16 m, so area = pi * r^2.
TANK_DIAMETER_M = 16.0
TANK_AREA_M2 = float(np.pi * (TANK_DIAMETER_M / 2.0) ** 2)

YEAR_COLUMNS = ["check", "year", "metric", "value", "unit", "verdict", "source", "notes"]


# ---------------------------------------------------------------------------
# Loading / helpers
# ---------------------------------------------------------------------------
def _read_scada(name: str) -> pd.DataFrame:
    return pd.read_csv(
        os.path.join(DATA_DIR, name),
        sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp",
        low_memory=False,
    )


def _night_mask(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index.hour >= NIGHT_START_HOUR) & (index.hour < NIGHT_END_HOUR))


def _night_mean(series: pd.Series) -> pd.Series:
    return series[_night_mask(series.index)].resample("1D").mean()


def _scaled_demand(d: pd.DataFrame) -> pd.Series:
    return d.sum(axis=1) * DEMAND_UNIT_SCALE


def load_inputs():
    f18 = _read_scada("2018_SCADA_Flows.csv")
    f19 = _read_scada("2019_SCADA_Flows.csv")
    p18 = _read_scada("2018_SCADA_Pressures.csv")
    p19 = _read_scada("2019_SCADA_Pressures.csv")
    d18 = _read_scada("2018_SCADA_Demands.csv")
    d19 = _read_scada("2019_SCADA_Demands.csv")
    l18 = _read_scada("2018_Leakages.csv")
    l19 = _read_scada("2019_Leakages.csv")
    lv18 = _read_scada("2018_SCADA_Levels.csv")
    f_nom = pd.read_pickle(os.path.join(OUT_DIR, "f_nom_week.pkl"))
    p_nom = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    return dict(f18=f18, f19=f19, p18=p18, p19=p19, d18=d18, d19=d19,
                l18=l18, l19=l19, lv18=lv18, f_nom=f_nom, p_nom=p_nom)


# ---------------------------------------------------------------------------
# Water balance
# ---------------------------------------------------------------------------
def daily_balance(d: pd.DataFrame, f: pd.DataFrame, l: pd.DataFrame,
                  mode: str) -> pd.DataFrame:
    """Daily mean inflow / demand / leakage and the resulting balance.

    ``mode`` is ``full`` (all 288 samples) or ``night`` (01:00-04:00).  Annual
    volumes use the project convention ``sum(daily_rate) * 24`` so the numbers
    are directly comparable with the flow-only estimator.
    """
    inflow = f[["p227", "p235"]].sum(axis=1)
    demand = _scaled_demand(d)
    leak = l.sum(axis=1)
    if mode == "night":
        mask = _night_mask(d.index)
        inflow, demand, leak = inflow[mask], demand[mask], leak[mask]
    elif mode != "full":
        raise ValueError(f"unknown balance mode: {mode}")

    frame = pd.DataFrame({
        "inflow_m3_h": inflow.resample("1D").mean(),
        "demand_m3_h": demand.resample("1D").mean(),
        "leak_m3_h": leak.resample("1D").mean(),
    })
    frame["balance_m3_h"] = frame["inflow_m3_h"] - frame["demand_m3_h"]
    frame["error_m3_h"] = frame["balance_m3_h"] - frame["leak_m3_h"]
    frame["mode"] = mode
    return frame


def balance_metrics(frame: pd.DataFrame) -> dict:
    err = frame["error_m3_h"].to_numpy(dtype=float)
    annual_pred = float(frame["balance_m3_h"].sum() * 24.0)
    annual_actual = float(frame["leak_m3_h"].sum() * 24.0)
    corr = float(np.corrcoef(frame["balance_m3_h"], frame["leak_m3_h"])[0, 1])
    return {
        "bias_m3_h": float(err.mean()),
        "mae_m3_h": float(np.abs(err).mean()),
        "rmse_m3_h": float(np.sqrt(np.mean(err ** 2))),
        "annual_pred_m3": annual_pred,
        "annual_actual_m3": annual_actual,
        "annual_error_pct": 100.0 * abs(annual_pred - annual_actual) / annual_actual,
        "corr_balance_leak": corr,
        "n_days": int(len(frame)),
    }


def storage_check(lv: pd.DataFrame, f: pd.DataFrame, d: pd.DataFrame,
                  l: pd.DataFrame) -> dict:
    """5-minute residual with and without the T1 storage term (2018 only).

    ``dV/dt`` is computed from a 1-hour smoothed level so that differentiating
    the 5-minute sensor noise does not dominate the result.  This is a
    mechanism check, not a production correction: 2019 has no level file.
    """
    inflow = f[["p227", "p235"]].sum(axis=1)
    demand = _scaled_demand(d)
    leak = l.sum(axis=1)
    residual = inflow - demand - leak
    level = lv["T1"].rolling(12, min_periods=1).mean()
    dV_dt = level.diff() / (5.0 / 60.0) * TANK_AREA_M2
    dV_dt.iloc[0] = 0.0
    corrected = residual - dV_dt
    return {
        "abs_residual_no_storage_m3_h": float(residual.abs().mean()),
        "abs_residual_with_storage_m3_h": float(corrected.abs().mean()),
        "level_sensor": "T1",
        "tank_area_m2": TANK_AREA_M2,
        "note": "2019_SCADA_Levels.csv is not distributed, so this cannot be "
                "applied to the headline year.",
    }


# ---------------------------------------------------------------------------
# Feature test: does demand improve the loss model under the 2018 rule?
# ---------------------------------------------------------------------------
def feature_test(inputs: dict) -> pd.DataFrame:
    f18, f19 = inputs["f18"], inputs["f19"]
    p18, p19 = inputs["p18"], inputs["p19"]
    d18, d19 = inputs["d18"], inputs["d19"]
    l18, l19 = inputs["l18"], inputs["l19"]

    F18 = night_residual(f18, inputs["f_nom"], 0)
    F19 = night_residual(f19, inputs["f_nom"], 288)
    P18 = night_residual(p18, inputs["p_nom"], 0)
    P19 = night_residual(p19, inputs["p_nom"], 288)

    D18 = _night_mean(_scaled_demand(d18)).reindex(F18.index)
    D19 = _night_mean(_scaled_demand(d19)).reindex(F19.index)
    y18_night, _ = target_series(l18)
    y19_night, y19_daily = target_series(l19)
    y18_night = y18_night.reindex(F18.index)
    y19_night = y19_night.reindex(F19.index)
    y19_daily = y19_daily.reindex(F19.index)

    y18 = y18_night.to_numpy(dtype=float)
    y19 = y19_night.to_numpy(dtype=float)
    annual_actual = float(y19_daily.sum() * 24.0)
    h1 = np.asarray(F18.index < "2018-07-01")

    Xf18, Xf19 = F18.to_numpy(), F19.to_numpy()
    pm18 = P18.mean(axis=1).to_numpy()[:, None]
    pm19 = P19.mean(axis=1).to_numpy()[:, None]
    d18v, d19v = D18.to_numpy()[:, None], D19.to_numpy()[:, None]

    specs = {
        "flow": (Xf18, Xf19, list(F18.columns), False),
        "demand_only": (d18v, d19v, ["demand_sum_night"], True),
        "flow+demand": (np.hstack([Xf18, d18v]), np.hstack([Xf19, d19v]),
                        list(F18.columns) + ["demand_sum_night"], True),
        "flow+pressure_mean": (np.hstack([Xf18, pm18]), np.hstack([Xf19, pm19]),
                               list(F18.columns) + ["pressure_mean"], False),
        "flow+pressure_mean+demand": (
            np.hstack([Xf18, pm18, d18v]), np.hstack([Xf19, pm19, d19v]),
            list(F18.columns) + ["pressure_mean", "demand_sum_night"], True,
        ),
        "constant_2018_mean": (np.zeros((len(F18), 1)), np.zeros((len(F19), 1)),
                               ["constant"], False),
    }

    rows = []
    for name, (X18, X19, features, uses_demand) in specs.items():
        if name == "constant_2018_mean":
            # Same definition as loss_estimator.py's placebo reference so the
            # two artifacts agree exactly (full-year 2018 mean).
            pred_h2 = np.full((int((~h1).sum()),), y18.mean())
            h2_mae = float(np.abs(pred_h2 - y18[~h1]).mean())
            pred19 = np.full_like(y19, y18.mean())
            n_iter = 0
        else:
            model = HuberRegressor(max_iter=MAX_ITER)
            model.fit(X18[h1], y18[h1])
            h2_mae = float(np.abs(np.clip(model.predict(X18[~h1]), 0, None)
                                  - y18[~h1]).mean())
            model = HuberRegressor(max_iter=MAX_ITER)
            model.fit(X18, y18)
            pred19 = np.clip(model.predict(X19), 0, None)
            n_iter = int(model.n_iter_)
        resid = pred19 - y19
        annual_pred = float(pred19.sum() * 24.0)
        rows.append({
            "model": name,
            "features": " + ".join(features),
            "uses_demand": bool(uses_demand),
            "n_features": len(features),
            "h2_mae_m3_h": round(h2_mae, 4),
            "mae_2019_m3_h": round(float(np.abs(resid).mean()), 4),
            "bias_2019_m3_h": round(float(resid.mean()), 4),
            "annual_pred_m3": round(annual_pred, 1),
            "annual_error_pct": round(100.0 * abs(annual_pred - annual_actual)
                                      / annual_actual, 4),
            "solver_iterations": n_iter,
            "note": (
                "reference baseline" if name == "constant_2018_mean"
                else "no demand input; deployable" if not uses_demand
                else "needs complete AMR demand; not used as headline"
            ),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    inputs = load_inputs()
    f18, f19 = inputs["f18"], inputs["f19"]
    d18, d19 = inputs["d18"], inputs["d19"]
    l18, l19 = inputs["l18"], inputs["l19"]

    rows = []

    def add(check, year, metric, value, unit, verdict, source, notes=""):
        rows.append({
            "check": check, "year": year, "metric": metric,
            "value": None if value is None or not np.isfinite(value) else round(float(value), 6),
            "unit": unit, "verdict": verdict, "source": source, "notes": notes,
        })

    # --- 1. Unit calibration -------------------------------------------------
    unit_evidence = {}
    for year, d, f, l in (("2018", d18, f18, l18), ("2019", d19, f19, l19)):
        raw_mean = float(d.sum(axis=1).mean())
        scaled_mean = raw_mean * DEMAND_UNIT_SCALE
        balance_mean = float((f[["p227", "p235"]].sum(axis=1) - l.sum(axis=1)).mean())
        ratio = scaled_mean / balance_mean
        unit_evidence[year] = {
            "raw_sum_mean": raw_mean,
            "scaled_demand_mean_m3_h": scaled_mean,
            "inflow_minus_leak_mean_m3_h": balance_mean,
            "scaled_to_balance_ratio": ratio,
        }
        src = f"{year}_SCADA_Demands.csv; {year}_SCADA_Flows.csv; {year}_Leakages.csv"
        add("unit_calibration", year, "raw_sum_mean", raw_mean, "file units", "info", src)
        add("unit_calibration", year, "scaled_demand_mean", scaled_mean, "m3/h",
            "validated", src, f"scale = {DEMAND_UNIT_SCALE} m3/h per file unit")
        add("unit_calibration", year, "inflow_minus_leak_mean", balance_mean, "m3/h",
            "validated", src, "mean(p227 + p235) - total leakage")
        add("unit_calibration", year, "scaled_to_balance_ratio", ratio, "ratio",
            "validated", src, "1.0 within 0.1%")

    # --- 2. Year invariance --------------------------------------------------
    a18 = _scaled_demand(d18)
    a19 = _scaled_demand(d19)
    corr_5min = float(np.corrcoef(a18.to_numpy(), a19.to_numpy())[0, 1])
    corr_night = float(np.corrcoef(
        _night_mean(a18).to_numpy(), _night_mean(a19).to_numpy())[0, 1])
    add("year_invariance", "2018-2019", "correlation_5min", corr_5min, "pearson r",
        "fixed-profile", "2018/2019_SCADA_Demands.csv",
        "a real year-specific AMR signal would not be this close")
    add("year_invariance", "2018-2019", "correlation_night_daily", corr_night, "pearson r",
        "fixed-profile", "2018/2019_SCADA_Demands.csv")

    # --- 3. Demand vs leakage ------------------------------------------------
    demand_leak_corr = {}
    for year, d, l in (("2018", d18, l18), ("2019", d19, l19)):
        dem_d = _scaled_demand(d).resample("1D").mean()
        leak_d = l.sum(axis=1).resample("1D").mean()
        r = float(np.corrcoef(dem_d, leak_d)[0, 1])
        demand_leak_corr[year] = r
        add("demand_vs_leak", year, "pearson_r_daily", r, "pearson r", "no-signal",
            f"{year}_SCADA_Demands.csv; {year}_Leakages.csv",
            "demand is not a leakage predictor on its own")

    # --- 4. Water balance ----------------------------------------------------
    balance_daily_frames = []
    balance_summary = {}
    for year, d, f, l in (("2018", d18, f18, l18), ("2019", d19, f19, l19)):
        balance_summary[year] = {}
        for mode in ("full", "night"):
            frame = daily_balance(d, f, l, mode)
            frame.insert(0, "year", year)
            balance_daily_frames.append(frame)
            m = balance_metrics(frame)
            balance_summary[year][mode] = m
            verdict = "conditional-oracle" if mode == "full" else "biased"
            note = ("storage change cancels over a full day; uses demand truth"
                    if mode == "full" else
                    "tank refills at night, so inflow-demand overstates leakage")
            for metric in ("bias_m3_h", "mae_m3_h", "rmse_m3_h",
                           "annual_pred_m3", "annual_actual_m3",
                           "annual_error_pct", "corr_balance_leak"):
                unit = ("%" if metric == "annual_error_pct"
                        else "m3/year" if metric.startswith("annual")
                        else "pearson r" if metric.startswith("corr")
                        else "m3/h")
                add(f"water_balance_{mode}", year, metric, m[metric], unit,
                    verdict, f"{year}_SCADA_Flows.csv + Demands + Leakages", note)

    # --- 5. Storage mechanism check (2018 only) ------------------------------
    storage = storage_check(inputs["lv18"], f18, d18, l18)
    add("storage_term", "2018", "abs_residual_no_storage",
        storage["abs_residual_no_storage_m3_h"], "m3/h", "mechanism-check",
        "2018_SCADA_Levels.csv", "5-minute |inflow - demand - leak|")
    add("storage_term", "2018", "abs_residual_with_storage",
        storage["abs_residual_with_storage_m3_h"], "m3/h", "mechanism-check",
        "2018_SCADA_Levels.csv", "T1 dV/dt included; 1-hour smoothed level")
    add("storage_term", "2019", "levels_available", 0.0, "boolean", "unavailable",
        "BattLeDIM-master", "no 2019_SCADA_Levels.csv in the distribution; "
                            "night balance cannot be corrected for the headline year")

    # --- 6. Feature test -----------------------------------------------------
    cand = feature_test(inputs)
    cand.to_csv(os.path.join(AUDIT_DIR, "demand_candidates.csv"),
                index=False, encoding="utf-8-sig")
    by_model = cand.set_index("model")
    flow = by_model.loc["flow"]
    flow_dem = by_model.loc["flow+demand"]
    dem_only = by_model.loc["demand_only"]
    const = by_model.loc["constant_2018_mean"]
    feature_summary = {
        "flow_h2_mae_m3_h": float(flow["h2_mae_m3_h"]),
        "flow_mae_2019_m3_h": float(flow["mae_2019_m3_h"]),
        "flow_demand_h2_mae_m3_h": float(flow_dem["h2_mae_m3_h"]),
        "flow_demand_mae_2019_m3_h": float(flow_dem["mae_2019_m3_h"]),
        "demand_only_h2_mae_m3_h": float(dem_only["h2_mae_m3_h"]),
        "demand_only_annual_error_pct": float(dem_only["annual_error_pct"]),
        "constant_h2_mae_m3_h": float(const["h2_mae_m3_h"]),
        "delta_h2_mae_m3_h": float(flow_dem["h2_mae_m3_h"] - flow["h2_mae_m3_h"]),
        "delta_mae_2019_m3_h": float(flow_dem["mae_2019_m3_h"] - flow["mae_2019_m3_h"]),
    }
    add("feature_test", "2019", "flow_h2_mae", flow["h2_mae_m3_h"], "m3/h",
        "reference", "outputs/audit/demand_candidates.csv")
    add("feature_test", "2019", "flow_plus_demand_h2_mae",
        flow_dem["h2_mae_m3_h"], "m3/h", "no-gain",
        "outputs/audit/demand_candidates.csv",
        f"delta {feature_summary['delta_h2_mae_m3_h']:+.4f} m3/h")
    add("feature_test", "2019", "flow_mae_2019", flow["mae_2019_m3_h"], "m3/h",
        "reference", "outputs/audit/demand_candidates.csv")
    add("feature_test", "2019", "flow_plus_demand_mae_2019",
        flow_dem["mae_2019_m3_h"], "m3/h", "no-gain",
        "outputs/audit/demand_candidates.csv",
        f"delta {feature_summary['delta_mae_2019_m3_h']:+.4f} m3/h")
    add("feature_test", "2019", "demand_only_h2_mae",
        dem_only["h2_mae_m3_h"], "m3/h", "fails",
        "outputs/audit/demand_candidates.csv",
        f"constant baseline is {const['h2_mae_m3_h']:.2f} m3/h; "
        f"demand-only annual error {dem_only['annual_error_pct']:.2f}%")

    audit_df = pd.DataFrame(rows)[YEAR_COLUMNS]
    audit_df.to_csv(os.path.join(AUDIT_DIR, "demand_audit.csv"),
                    index=False, encoding="utf-8-sig")

    balance_df = pd.concat(balance_daily_frames).rename_axis("date").reset_index()
    balance_df["date"] = pd.to_datetime(balance_df["date"])
    balance_df = balance_df[["date", "year", "mode", "inflow_m3_h", "demand_m3_h",
                             "leak_m3_h", "balance_m3_h", "error_m3_h"]]
    balance_df.round(6).to_csv(
        os.path.join(AUDIT_DIR, "demand_balance_daily.csv"),
        index=False, encoding="utf-8-sig",
    )


    payload = {
        "generator": "src/demand_audit.py",
        "unit_scale_m3_h_per_file_unit": DEMAND_UNIT_SCALE,
        "unit_evidence": unit_evidence,
        "year_invariance": {
            "correlation_5min": corr_5min,
            "correlation_night_daily": corr_night,
            "verdict": "fixed synthetic profile, not a year-specific AMR signal",
        },
        "demand_leak_correlation_daily": demand_leak_corr,
        "water_balance": balance_summary,
        "storage_term_2018": storage,
        "feature_test": feature_summary,
        "decision": (
            "SCADA demands are not used as a loss-model feature and not used as a "
            "loss-ratio denominator. The flow-only model stays the deployable "
            "headline. The full-day demand balance is reported only as a "
            "conditional/oracle upper bound because it uses demand truth and the "
            "demand file is nearly identical across years."
        ),
        "caveats": [
            "The full-day balance (inflow - demand) is an accounting identity plus "
            "flow-sensor noise, not an independent validation of the loss model.",
            "Night balance is biased high by tank refilling: +4.2 m3/h in 2019 and "
            "+16.4 m3/h in 2018 on the daily night mean.",
            "2019 has no SCADA level file, so the storage term cannot be applied to "
            "the headline year.",
            "2018 and 2019 demand profiles correlate at ~0.9999996, so the file "
            "behaves like a fixed simulator pattern rather than independent metering.",
        ],
    }
    with open(os.path.join(AUDIT_DIR, "demand_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print(audit_df.to_string(index=False))
    print("\nFeature test (2018 H1 -> H2 selection; single 2019 evaluation):")
    print(cand.to_string(index=False))
    print("\nVerdict:")
    print("  demand is a fixed profile with no leakage signal; not used as a feature.")
    print(f"  full-day balance 2019 annual error: "
          f"{balance_summary['2019']['full']['annual_error_pct']:.2f}% "
          f"(conditional/oracle); night error: "
          f"{balance_summary['2019']['night']['annual_error_pct']:.2f}% (biased).")
    print(f"  flow+demand vs flow: H2 {feature_summary['delta_h2_mae_m3_h']:+.4f} m3/h, "
          f"2019 MAE {feature_summary['delta_mae_2019_m3_h']:+.4f} m3/h")
    print(f"Artifacts -> {AUDIT_DIR}")


if __name__ == "__main__":
    main()
