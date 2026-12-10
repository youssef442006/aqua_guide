"""
AquaGuard AI — Results Audit & Honest Reporting Layer
=====================================================

This script does NOT train or change any model. It re-derives every headline
number from saved artifacts and the original SCADA data, attaches 95%
confidence intervals, and writes a traceable results manifest.

Outputs (all under outputs/audit/):
    metrics.csv                  one row per reported metric
    detection_delay.csv          per-leak detection delays (dual-channel)
    delay_distribution.csv       delay distribution summary
    localization_metrics.csv     model vs baseline localization errors
    localization_errors.csv      per-leak localization errors for all methods
    loss_metrics.csv             loss-estimator bias / CI / sensitivity
    results_manifest.json        machine-readable manifest for the dashboard
    RESULTS_AUDIT.md             human-readable audit report

Statistical conventions
-----------------------
* Proportions (recall, precision, top-1 accuracy): Wilson score 95% CI.
* Continuous metrics (localization error, loss bias): percentile bootstrap
  95% CI over the 19 leaks / 8760 hours (5000 resamples, seed 42).
* "2018-supervised calibration" means thresholds were selected on 2018 H2
  real leak labels. The 2019 evaluation is single-shot ONLY IF the model was
  not revised after 2019 results were seen; artifacts cannot prove that.

Run:
    py -3.12 src/results_audit.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import re
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import evaluate_alarms, parse_leakages_info  # noqa: E402

SEED = 42
BOOTSTRAP_B = 5000
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
AUDIT_DIR = os.path.join(OUT_DIR, "audit")
os.makedirs(AUDIT_DIR, exist_ok=True)

CALIBRATION_LABEL = "2018-supervised calibration (2018 H2 real leak labels)"
TEST_LABEL = "2019 hold-out (single-shot status unverified; 19 real leaks)"


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(
    values: Sequence[float],
    fn: Callable[[np.ndarray], float] = np.median,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for a statistic of i.i.d. observations."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(B, dtype=float)
    for i in range(B):
        sample = rng.choice(arr, size=arr.size, replace=True)
        stats[i] = fn(sample)
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def describe(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {k: float("nan") for k in ("n", "mean", "median", "q1", "q3", "iqr", "p90", "max", "min")}
    q1, q3 = np.percentile(arr, [25, 75])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
        "min": float(arr.min()),
    }


# ---------------------------------------------------------------------------
# Data loading / residual construction
# ---------------------------------------------------------------------------
def load_pressures() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p18 = pd.read_csv(
        os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"),
        sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp",
    )
    p19 = pd.read_csv(
        os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"),
        sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp",
    )
    p_nom = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    return p18, p19, p_nom


def build_scada_residuals(
    p18: pd.DataFrame, p19: pd.DataFrame, p_nom: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the matched-EPANET residual space used by the detectors."""
    n18, n19 = len(p18), len(p19)
    pn18 = np.tile(p_nom.values, (n18 // 2016 + 2, 1))[:n18]
    pn19 = np.tile(p_nom.values, ((n19 + 288) // 2016 + 2, 1))[288:288 + n19]
    pr18 = pd.DataFrame(p18.values - pn18, index=p18.index, columns=p18.columns)
    pr19 = pd.DataFrame(p19.values - pn19, index=p19.index, columns=p19.columns)
    sc18 = pr18.sub(pr18.median(axis=1), axis=0)
    sc19 = pr19.sub(pr19.median(axis=1), axis=0)
    return sc18, sc19


def leak_windows(leaks: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    l18 = leaks[(leaks["startTime"] >= "2018-07-01") & (leaks["startTime"] < "2019-01-01")]
    l19 = leaks[leaks["startTime"] >= "2019-01-01"]
    return l18, l19


# ---------------------------------------------------------------------------
# Detector 1: calibrated Dual-Channel (reproduced from baseline_dual_channel.py)
# ---------------------------------------------------------------------------
def dual_channel_signals(sc18: pd.DataFrame, sc19: pd.DataFrame):
    f18 = sc18.rolling(12, min_periods=1).mean()
    f19 = sc19.rolling(12, min_periods=1).mean()
    fdrop18 = f18.shift(288).bfill() - f18
    fdrop19 = f19.shift(288).bfill() - f19
    fstd = fdrop18.iloc[288:2016].std().clip(lower=0.03)
    fs18 = pd.Series(
        np.sort(fdrop18.div(fstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1),
        index=sc18.index,
    )
    fs19 = pd.Series(
        np.sort(fdrop19.div(fstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1),
        index=sc19.index,
    )

    s18 = sc18.rolling(72, min_periods=1).mean()
    s19 = sc19.rolling(72, min_periods=1).mean()
    sdrop18 = s18.rolling(2016, min_periods=288).median().shift(72).bfill() - s18
    sdrop19 = s19.rolling(2016, min_periods=288).median().shift(72).bfill() - s19
    sstd = sdrop18.iloc[72:2016].std().clip(lower=0.03)
    ss18 = pd.Series(
        np.sort(sdrop18.div(sstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1),
        index=sc18.index,
    )
    ss19 = pd.Series(
        np.sort(sdrop19.div(sstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1),
        index=sc19.index,
    )
    return fs18, fs19, ss18, ss19


def dual_alarms(fsig: pd.Series, ssig: pd.Series, z_fast: float, z_slow: float,
                cooldown_days: float = 5) -> List[pd.Timestamp]:
    trig = ((fsig > z_fast).rolling(6).sum() >= 6) | ((ssig > z_slow).rolling(12).sum() >= 12)
    alarms: List[pd.Timestamp] = []
    last = pd.Timestamp("2000-01-01")
    for ts, v in trig.items():
        if v and (ts - last) > pd.Timedelta(days=cooldown_days):
            alarms.append(ts)
            last = ts
    return alarms


def calibrate_dual(
    fs18: pd.Series, ss18: pd.Series, l18: pd.DataFrame
) -> Tuple[float, float, float]:
    best_f1, best_zf, best_zs = -1.0, 6.5, 8.5
    for zf in (5.5, 6.5, 7.5):
        for zs in (7.5, 8.5, 9.5):
            alarms = dual_alarms(fs18.loc["2018-07-01":], ss18.loc["2018-07-01":], zf, zs)
            ev = evaluate_alarms(
                alarms, l18, match_days=7, n_random_trials=0,
                index_range=fs18.loc["2018-07-01":].index,
            )
            # Reproduce the source script exactly: strict '>' keeps the first
            # threshold pair that attains the best 2018 H2 F1.
            if ev["f1"] > best_f1:
                best_f1, best_zf, best_zs = ev["f1"], zf, zs
    return best_zf, best_zs, best_f1


def random_alarm_baseline(
    index: pd.DatetimeIndex,
    n_alarms: int,
    leaks: pd.DataFrame,
    match_days: float,
    trials: int = 300,
    seed: int = SEED,
) -> np.ndarray:
    """Recall of `n_alarms` uniformly random alarms on the same 2019 timeline.

    This is the null model for the cooldown comparison: it asks how much recall a
    detector would get purely from raising more alarms, with the same count and
    the same one-to-one matching rule.
    """
    rng = np.random.default_rng(seed)
    pool = index.to_numpy()
    recalls = []
    for _ in range(trials):
        draws = sorted(pd.to_datetime(rng.choice(pool, size=n_alarms, replace=False)))
        ev = evaluate_alarms(draws, leaks, match_days=match_days,
                             n_random_trials=0, index_range=index)
        recalls.append(float(ev["recall"]))
    return np.asarray(recalls, dtype=float)



def matched_delays(alarms: List[pd.Timestamp], leaks: pd.DataFrame,
                   match_days: float) -> pd.DataFrame:
    """One-to-one greedy matching identical to final_pipeline.evaluate_alarms."""
    used, rows = set(), []
    for _, leak in leaks.iterrows():
        w_s = leak["startTime"] - pd.Timedelta(hours=2)
        w_e = min(leak["endTime"], leak["startTime"] + pd.Timedelta(days=match_days))
        cand = [(i, a) for i, a in enumerate(alarms) if i not in used and w_s <= a <= w_e]
        if cand:
            i, a = min(cand, key=lambda x: abs((x[1] - leak["startTime"]).total_seconds()))
            used.add(i)
            rows.append({
                "pipe": leak["linkID"],
                "type": leak["leakType"],
                "startTime": leak["startTime"],
                "alarmTime": a,
                "delay_h": (a - leak["startTime"]).total_seconds() / 3600.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Detector 2: Z-only slow-pressure detector (reproduced from final_pipeline.py)
# ---------------------------------------------------------------------------
def z_only_signals(sc18: pd.DataFrame, sc19: pd.DataFrame):
    s18 = sc18.rolling(72, min_periods=1).mean()
    s19 = sc19.rolling(72, min_periods=1).mean()
    drop18 = s18.rolling(2016, min_periods=288).median().shift(72).bfill() - s18
    drop19 = s19.rolling(2016, min_periods=288).median().shift(72).bfill() - s19
    std_s = drop18.iloc[72:2016].std().clip(lower=0.03)
    z18 = drop18.div(std_s, axis=1).clip(lower=0)
    z19 = drop19.div(std_s, axis=1).clip(lower=0)
    sig18 = pd.Series(np.sort(z18.values, axis=1)[:, -3:].mean(axis=1), index=sc18.index)
    sig19 = pd.Series(np.sort(z19.values, axis=1)[:, -3:].mean(axis=1), index=sc19.index)
    return sig18, sig19, drop19


def extract_sustained_alarms(sig: pd.Series, z_th: float,
                             cooldown_days: int = 5) -> List[pd.Timestamp]:
    sust = (sig > z_th).rolling(12).sum() >= 12
    alarms: List[pd.Timestamp] = []
    last = pd.Timestamp("2000-01-01")
    for ts, v in sust.items():
        if v and (ts - last) > pd.Timedelta(days=cooldown_days):
            alarms.append(ts)
            last = ts
    return alarms


def calibrate_z(sig18: pd.Series, l18: pd.DataFrame) -> Tuple[float, float]:
    best_f1, best_z = -1.0, 7.0
    for zc in (5.0, 6.5, 8.0, 10.0):
        alarms = extract_sustained_alarms(sig18.loc["2018-07-01":], zc)
        ev = evaluate_alarms(
            alarms, l18, match_days=7, n_random_trials=0,
            index_range=sig18.loc["2018-07-01":].index,
        )
        if (ev["f1"], zc) > (best_f1, best_z):
            best_f1, best_z = ev["f1"], zc
    return best_z, best_f1


# ---------------------------------------------------------------------------
# Metric row helper
# ---------------------------------------------------------------------------
def metric_row(
    section: str,
    model: str,
    protocol: str,
    metric: str,
    value: float,
    ci_low: float = float("nan"),
    ci_high: float = float("nan"),
    n: Optional[int] = None,
    unit: str = "",
    source: str = "",
    traceable: bool = True,
    notes: str = "",
) -> Dict:
    return {
        "section": section,
        "model": model,
        "protocol": protocol,
        "metric": metric,
        "value": None if (value is None or not np.isfinite(value)) else round(float(value), 4),
        "ci95_low": None if (ci_low is None or not np.isfinite(ci_low)) else round(float(ci_low), 4),
        "ci95_high": None if (ci_high is None or not np.isfinite(ci_high)) else round(float(ci_high), 4),
        "n": n,
        "unit": unit,
        "source_artifact": source,
        "traceable": bool(traceable),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Localization helpers
# ---------------------------------------------------------------------------
def build_geometry():
    import networkx as nx
    import wntr

    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    pipe_xy = {}
    for pid in wn.pipe_name_list:
        link = wn.get_link(pid)
        pipe_xy[pid] = np.array([
            (link.start_node.coordinates[0] + link.end_node.coordinates[0]) / 2.0,
            (link.start_node.coordinates[1] + link.end_node.coordinates[1]) / 2.0,
        ])
    G = nx.Graph()
    for pid in wn.pipe_name_list:
        link = wn.get_link(pid)
        G.add_edge(link.start_node_name, link.end_node_name, weight=float(link.length), pid=pid)
    return wn, pipe_xy, G


def localization_summary(errors: Sequence[float]) -> Dict[str, float]:
    d = describe(errors)
    d["median_ci_low"], d["median_ci_high"] = bootstrap_ci(errors, np.median)
    d["mean_ci_low"], d["mean_ci_high"] = bootstrap_ci(errors, np.mean)
    arr = np.asarray(errors, dtype=float)
    d["frac_gt_500m"] = float(np.mean(arr > 500.0))
    d["frac_gt_1000m"] = float(np.mean(arr > 1000.0))
    return d


def main() -> None:
    generated_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    p18, p19, p_nom = load_pressures()
    leaks = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))
    l18, l19 = leak_windows(leaks)
    sc18, sc19 = build_scada_residuals(p18, p19, p_nom)

    metrics: List[Dict] = []
    detection_delay_frames: List[pd.DataFrame] = []
    loc_error_frames: List[pd.DataFrame] = []

    # =======================================================================
    # 1. DETECTION — Dual-Channel
    # =======================================================================
    fs18, fs19, ss18, ss19 = dual_channel_signals(sc18, sc19)
    zf, zs, cal_f1 = calibrate_dual(fs18, ss18, l18)
    alarms_dual = dual_alarms(fs19, ss19, zf, zs)
    dual_protocol = f"Dual-Channel Zf>{zf} / Zs>{zs}; {CALIBRATION_LABEL}; {TEST_LABEL}"
    dual_rows = {}
    for label, mdays in (("6h", 0.25), ("24h", 1.0), ("7d", 7.0)):
        ev = evaluate_alarms(alarms_dual, l19, match_days=mdays, n_random_trials=0,
                             index_range=p19.index)
        rec_lo, rec_hi = wilson_ci(ev["tp"], len(l19))
        prec_lo, prec_hi = wilson_ci(ev["tp"], ev["n_alarms"])
        dual_rows[label] = ev
        metrics += [
            metric_row("detection", "Dual-Channel", dual_protocol,
                       f"recall@{label}", ev["recall"], rec_lo, rec_hi, len(l19),
                       "fraction", "recomputed from 2019_SCADA_Pressures.csv; 2018 H2 calibration",
                       True, f"{ev['tp']}/{len(l19)} real leaks matched"),
            metric_row("detection", "Dual-Channel", dual_protocol,
                       f"precision@{label}", ev["precision"], prec_lo, prec_hi, ev["n_alarms"],
                       "fraction", "recomputed from 2019_SCADA_Pressures.csv",
                       True, f"{ev['tp']} TP / {ev['n_alarms']} alarms"),
            metric_row("detection", "Dual-Channel", dual_protocol,
                       f"f1@{label}", ev["f1"], n=len(l19), unit="fraction",
                       source="recomputed from 2019_SCADA_Pressures.csv"),
            metric_row("detection", "Dual-Channel", dual_protocol,
                       f"alarms@{label}", ev["n_alarms"], n=len(l19), unit="count",
                       source="recomputed from 2019_SCADA_Pressures.csv"),
        ]

    # Threshold-selection sensitivity: every 2018 H2 calibration candidate,
    # scored on 2019. This shows how fragile a single operating point is.
    dual_sensitivity = []
    for zf_c in (5.5, 6.5, 7.5):
        for zs_c in (7.5, 8.5, 9.5):
            al_c = dual_alarms(fs19, ss19, zf_c, zs_c)
            ev7_c = evaluate_alarms(al_c, l19, match_days=7.0, n_random_trials=0, index_range=p19.index)
            ev24_c = evaluate_alarms(al_c, l19, match_days=1.0, n_random_trials=0, index_range=p19.index)
            ev6_c = evaluate_alarms(al_c, l19, match_days=0.25, n_random_trials=0, index_range=p19.index)
            dual_sensitivity.append({
                "z_fast": zf_c, "z_slow": zs_c,
                "selected": bool(zf_c == zf and zs_c == zs),
                "alarms": ev7_c["n_alarms"],
                "recall_6h": round(ev6_c["recall"], 4),
                "recall_24h": round(ev24_c["recall"], 4),
                "recall_7d": round(ev7_c["recall"], 4),
                "precision_7d": round(ev7_c["precision"], 4),
                "median_delay_h": round(ev7_c["median_delay_h"], 2) if np.isfinite(ev7_c["median_delay_h"]) else None,
            })
    pd.DataFrame(dual_sensitivity).to_csv(
        os.path.join(AUDIT_DIR, "detection_threshold_sensitivity.csv"),
        index=False, encoding="utf-8-sig",
    )

    # -----------------------------------------------------------------------
    # 1b. Detection operating modes (alarm cooldown / refractory period)
    # -----------------------------------------------------------------------
    # The cooldown is a post-processing policy, not a fitted parameter. 2018 H2
    # contains only two new leaks and both are detected later than 24 h at every
    # cooldown, so 2018 labels cannot select a cooldown. We therefore report the
    # full recall/precision Pareto front and let the operator choose a mode.
    operating_modes = []
    for cd_h in (6, 12, 24, 48, 72, 120, 168):
        al_cd = dual_alarms(fs19, ss19, zf, zs, cooldown_days=cd_h / 24.0)
        row = {
            "cooldown_h": cd_h,
            "alarms": len(al_cd),
            "role": ("baseline (project default)" if cd_h == 120
                     else "fast-response candidate" if cd_h == 24 else ""),
        }
        for label, mdays in (("6h", 0.25), ("24h", 1.0), ("7d", 7.0)):
            ev_cd = evaluate_alarms(al_cd, l19, match_days=mdays, n_random_trials=0,
                                    index_range=p19.index)
            rec_lo, rec_hi = wilson_ci(ev_cd["tp"], len(l19))
            prec_lo, prec_hi = wilson_ci(ev_cd["tp"], ev_cd["n_alarms"])
            row[f"tp_{label}"] = ev_cd["tp"]
            row[f"recall_{label}"] = round(ev_cd["recall"], 4)
            row[f"recall_{label}_ci_low"] = round(rec_lo, 4)
            row[f"recall_{label}_ci_high"] = round(rec_hi, 4)
            row[f"precision_{label}"] = round(ev_cd["precision"], 4)
            row[f"precision_{label}_ci_low"] = round(prec_lo, 4)
            row[f"precision_{label}_ci_high"] = round(prec_hi, 4)
        d_cd = matched_delays(al_cd, l19, 7.0)
        row["median_delay_h"] = round(float(d_cd.delay_h.median()), 2) if len(d_cd) else None
        row["p90_delay_h"] = round(float(d_cd.delay_h.quantile(0.9)), 2) if len(d_cd) else None

        # Random-alarm null: same alarm count, uniform in time, same matching.
        rand_recall = random_alarm_baseline(p19.index, len(al_cd), l19, match_days=1.0)
        row["random_recall_24h_mean"] = round(float(rand_recall.mean()), 4)
        row["random_recall_24h_p95"] = round(float(np.percentile(rand_recall, 95)), 4)
        row["excess_recall_24h"] = round(float(row["recall_24h"] - rand_recall.mean()), 4)
        row["random_p_value_24h"] = round(
            float((1 + np.sum(rand_recall >= row["recall_24h"])) / (len(rand_recall) + 1)), 4
        )
        row["random_trials"] = int(len(rand_recall))

        operating_modes.append(row)

    modes_df = pd.DataFrame(operating_modes)
    modes_df.to_csv(os.path.join(AUDIT_DIR, "detection_operating_modes.csv"),
                    index=False, encoding="utf-8-sig")

    mode_protocol = (f"Dual-Channel Zf>{zf} / Zs>{zs}; alarm cooldown varied; "
                     f"{CALIBRATION_LABEL}; {TEST_LABEL}")
    for row in operating_modes:
        model_name = f"Dual-Channel (cooldown {row['cooldown_h']}h)"
        metrics += [
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "recall@24h", row["recall_24h"], row["recall_24h_ci_low"],
                       row["recall_24h_ci_high"], len(l19), "fraction",
                       "outputs/audit/detection_operating_modes.csv", True,
                       f"{row['tp_24h']}/{len(l19)} real leaks; {row['alarms']} alarms"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "recall@6h", row["recall_6h"], row["recall_6h_ci_low"],
                       row["recall_6h_ci_high"], len(l19), "fraction",
                       "outputs/audit/detection_operating_modes.csv", True,
                       f"{row['tp_6h']}/{len(l19)} real leaks"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "recall@7d", row["recall_7d"], row["recall_7d_ci_low"],
                       row["recall_7d_ci_high"], len(l19), "fraction",
                       "outputs/audit/detection_operating_modes.csv", True,
                       f"{row['tp_7d']}/{len(l19)} real leaks"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "precision@7d", row["precision_7d"], row["precision_7d_ci_low"],
                       row["precision_7d_ci_high"], row["alarms"], "fraction",
                       "outputs/audit/detection_operating_modes.csv", traceable=True,
                       notes=f"{row['tp_7d']} TP / {row['alarms']} alarms"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "median_detection_delay", row["median_delay_h"], n=row["tp_7d"],
                       unit="hours", source="outputs/audit/detection_operating_modes.csv",
                       traceable=True, notes=f"P90 {row['p90_delay_h']} h"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "random_recall@24h_mean", row["random_recall_24h_mean"], n=None,
                       unit="fraction", source="outputs/audit/detection_operating_modes.csv",
                       traceable=True,
                       notes=f"{row['random_trials']} uniform random alarm sets with the same "
                             f"alarm count ({row['alarms']})"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "excess_recall@24h_over_random", row["excess_recall_24h"], n=None,
                       unit="fraction", source="outputs/audit/detection_operating_modes.csv",
                       traceable=True,
                       notes=f"observed - random = {row['recall_24h']:.3f} - "
                             f"{row['random_recall_24h_mean']:.3f}"),
            metric_row("detection_operating_mode", model_name, mode_protocol,
                       "random_baseline_p_value@24h", row["random_p_value_24h"], n=None,
                       unit="p", source="outputs/audit/detection_operating_modes.csv",
                       traceable=True,
                       notes="one-sided empirical p (fraction of random sets reaching observed recall)"),
        ]

    fast_mode = next(r for r in operating_modes if r["cooldown_h"] == 24)
    base_mode = next(r for r in operating_modes if r["cooldown_h"] == 120)

    delays_dual = matched_delays(alarms_dual, l19, match_days=7.0)
    delays_dual["detector"] = "Dual-Channel"
    delays_dual["calibration"] = CALIBRATION_LABEL
    detection_delay_frames.append(delays_dual)
    dd = describe(delays_dual["delay_h"])
    dd_med_lo, dd_med_hi = bootstrap_ci(delays_dual["delay_h"], np.median)
    metrics += [
        metric_row("detection_delay", "Dual-Channel", dual_protocol,
                   "median_detection_delay", dd["median"], dd_med_lo, dd_med_hi,
                   dd["n"], "hours", "outputs/audit/detection_delay.csv", True,
                   f"IQR {dd['q1']:.1f}-{dd['q3']:.1f}h; P90 {dd['p90']:.1f}h; max {dd['max']:.1f}h"),
        metric_row("detection_delay", "Dual-Channel", dual_protocol,
                   "p90_detection_delay", dd["p90"], n=dd["n"], unit="hours",
                   source="outputs/audit/detection_delay.csv", traceable=True,
                   notes=f"mean {dd['mean']:.1f}h; max {dd['max']:.1f}h"),
        metric_row("detection_delay", "Dual-Channel", dual_protocol,
                   "max_detection_delay", dd["max"], n=dd["n"], unit="hours",
                   source="outputs/audit/detection_delay.csv"),
    ]
    for leak_type in ("abrupt", "incipient"):
        sub = delays_dual[delays_dual["type"] == leak_type]["delay_h"]
        if len(sub):
            s = describe(sub)
            metrics.append(metric_row(
                "detection_delay", "Dual-Channel", dual_protocol,
                f"median_detection_delay[{leak_type}]", s["median"], n=s["n"],
                unit="hours", source="outputs/audit/detection_delay.csv",
                notes=f"IQR {s['q1']:.1f}-{s['q3']:.1f}h; max {s['max']:.1f}h",
            ))

    # =======================================================================
    # 2. DETECTION — Z-only slow detector
    # =======================================================================
    sig18, sig19, drop19 = z_only_signals(sc18, sc19)
    z_best, z_cal_f1 = calibrate_z(sig18, l18)
    alarms_z = extract_sustained_alarms(sig19, z_best)
    z_protocol = f"Z-only slow pressure Z>{z_best}; {CALIBRATION_LABEL}; {TEST_LABEL}"
    for label, mdays in (("6h", 0.25), ("24h", 1.0), ("7d", 7.0)):
        ev = evaluate_alarms(alarms_z, l19, match_days=mdays, n_random_trials=0,
                             index_range=p19.index)
        rec_lo, rec_hi = wilson_ci(ev["tp"], len(l19))
        prec_lo, prec_hi = wilson_ci(ev["tp"], ev["n_alarms"])
        metrics += [
            metric_row("detection", "Z-only slow", z_protocol,
                       f"recall@{label}", ev["recall"], rec_lo, rec_hi, len(l19),
                       "fraction", "recomputed from 2019_SCADA_Pressures.csv", True,
                       f"{ev['tp']}/{len(l19)} real leaks matched"),
            metric_row("detection", "Z-only slow", z_protocol,
                       f"precision@{label}", ev["precision"], prec_lo, prec_hi, ev["n_alarms"],
                       "fraction", "recomputed from 2019_SCADA_Pressures.csv", True,
                       f"{ev['tp']} TP / {ev['n_alarms']} alarms"),
            metric_row("detection", "Z-only slow", z_protocol,
                       f"alarms@{label}", ev["n_alarms"], n=len(l19), unit="count",
                       source="recomputed from 2019_SCADA_Pressures.csv"),
        ]
    z_sensitivity = []
    for zc in (5.0, 6.5, 8.0, 10.0):
        al_c = extract_sustained_alarms(sig19, zc)
        ev7_c = evaluate_alarms(al_c, l19, match_days=7.0, n_random_trials=0, index_range=p19.index)
        ev24_c = evaluate_alarms(al_c, l19, match_days=1.0, n_random_trials=0, index_range=p19.index)
        z_sensitivity.append({
            "z_threshold": zc, "selected": bool(zc == z_best), "alarms": ev7_c["n_alarms"],
            "recall_24h": round(ev24_c["recall"], 4), "recall_7d": round(ev7_c["recall"], 4),
            "precision_7d": round(ev7_c["precision"], 4),
        })
    pd.DataFrame(z_sensitivity).to_csv(
        os.path.join(AUDIT_DIR, "detection_threshold_sensitivity_z.csv"),
        index=False, encoding="utf-8-sig",
    )

    delays_z = matched_delays(alarms_z, l19, match_days=7.0)
    delays_z["detector"] = f"Z-only (Z>{z_best})"
    delays_z["calibration"] = CALIBRATION_LABEL
    detection_delay_frames.append(delays_z)
    dz = describe(delays_z["delay_h"])
    dz_lo, dz_hi = bootstrap_ci(delays_z["delay_h"], np.median)
    metrics.append(metric_row(
        "detection_delay", "Z-only slow", z_protocol, "median_detection_delay",
        dz["median"], dz_lo, dz_hi, dz["n"], "hours",
        "outputs/audit/detection_delay.csv", True,
        f"IQR {dz['q1']:.1f}-{dz['q3']:.1f}h; P90 {dz['p90']:.1f}h; max {dz['max']:.1f}h",
    ))

    # =======================================================================
    # 3. DETECTION — V2 saved artifact (2019_v2_results.csv)
    # =======================================================================
    v2_path = os.path.join(OUT_DIR, "2019_v2_results.csv")
    v2 = pd.read_csv(v2_path)
    parsed = v2["detected"].astype(str).str.extract(r"YES\s*\(\+?([0-9.]+)h\)")
    v2_delay = pd.to_numeric(parsed[0], errors="coerce")
    v2_worked = v2.assign(delay_h=v2_delay)
    v2_protocol = (
        "MultiScaleSTGCN_V2 saved artifact (PROVENANCE GAP: generator script not in "
        "repo); delay parsed from outputs/2019_v2_results.csv; alarm list not saved"
    )
    for label, cutoff in (("6h", 6.0), ("24h", 24.0), ("7d", 168.0)):
        hit = int((v2_worked["delay_h"] <= cutoff).sum())
        # 19/19 rows say YES at 7d; delay <=7d for all
        denom = len(v2_worked)
        lo, hi = wilson_ci(hit, denom)
        metrics.append(metric_row(
            "detection", "MultiScaleSTGCN_V2 (saved artifact)", v2_protocol,
            f"recall@{label}", hit / denom, lo, hi, denom, "fraction",
            "outputs/2019_v2_results.csv", True,
            "detection-delay only; precision not traceable because alarm list was not saved",
        ))
    dd2 = describe(v2_worked["delay_h"])
    lo2, hi2 = bootstrap_ci(v2_worked["delay_h"], np.median)
    metrics.append(metric_row(
        "detection_delay", "MultiScaleSTGCN_V2 (saved artifact)", v2_protocol,
        "median_detection_delay", dd2["median"], lo2, hi2, dd2["n"], "hours",
        "outputs/2019_v2_results.csv", True,
        f"IQR {dd2['q1']:.1f}-{dd2['q3']:.1f}h; P90 {dd2['p90']:.1f}h; max {dd2['max']:.1f}h",
    ))
    v2_worked["detector"] = "MultiScaleSTGCN_V2 (artifact, provenance gap)"
    v2_worked["calibration"] = "artifact; generator/calibration provenance not recorded"
    detection_delay_frames.append(v2_worked[["pipe", "type", "delay_h", "detector", "calibration"]])

    # =======================================================================
    # 4. LOCALIZATION — saved models
    # =======================================================================
    localizers = [
        ("Unified ensemble @6h", os.path.join(OUT_DIR, "unified_2019_report.csv"), "loc_err_m", "pred_pipe", "true_pipe"),
        ("MultiScaleSTGCN_V2 @6h", os.path.join(OUT_DIR, "v2_stgcn_2019_report.csv"), "err_6h_m", None, "pipe"),
        ("MultiScaleSTGCN_V2 @24h", os.path.join(OUT_DIR, "v2_stgcn_2019_report.csv"), "err_24h_m", None, "pipe"),
        ("Legacy V2 Top-1", os.path.join(OUT_DIR, "2019_v2_results.csv"), "ml_coord_err_m", "pred_top1", "pipe"),
        ("Legacy V2 Best-Top5", os.path.join(OUT_DIR, "2019_v2_results.csv"), "best_top5_m", None, "pipe"),
    ]
    loc_summary: Dict[str, Dict[str, float]] = {}
    for name, path, col, pred_col, true_col in localizers:
        df = pd.read_csv(path)
        errs = df[col].astype(float)
        s = localization_summary(errs)
        top1 = None
        if pred_col is not None and pred_col in df.columns:
            top1 = float((df[pred_col].astype(str) == df[true_col].astype(str)).mean())
            t1lo, t1hi = wilson_ci(int((df[pred_col].astype(str) == df[true_col].astype(str)).sum()), len(df))
        else:
            t1lo = t1hi = float("nan")
        loc_summary[name] = s
        src = os.path.relpath(path, BASE_DIR)
        metrics += [
            metric_row("localization", name, "saved 2019 report; top-1 pipe error",
                       "median_error", s["median"], s["median_ci_low"], s["median_ci_high"],
                       s["n"], "m", src, True,
                       f"IQR {s['q1']:.1f}-{s['q3']:.1f}m; P90 {s['p90']:.1f}m; max {s['max']:.1f}m"),
            metric_row("localization", name, "saved 2019 report; top-1 pipe error",
                       "mean_error", s["mean"], s["mean_ci_low"], s["mean_ci_high"],
                       s["n"], "m", src, True,
                       f"frac >500m {100*s['frac_gt_500m']:.0f}%; frac >1000m {100*s['frac_gt_1000m']:.0f}%"),
            metric_row("localization", name, "saved 2019 report; top-1 pipe error",
                       "p90_error", s["p90"], n=s["n"], unit="m", source=src),
            metric_row("localization", name, "saved 2019 report; top-1 pipe error",
                       "max_error", s["max"], n=s["n"], unit="m", source=src),
        ]
        if top1 is not None:
            metrics.append(metric_row(
                "localization", name, "saved 2019 report; top-1 pipe error",
                "top1_accuracy", top1, t1lo, t1hi, len(df), "fraction", src, True,
                "exact pipe match",
            ))
            loc_error_frames.append(pd.DataFrame({
                "method": name, "pipe": df[true_col], "type": df["type"] if "type" in df else "",
                "error_m": errs.values, "exact_top1": (df[pred_col].astype(str) == df[true_col].astype(str)).values,
            }))

    # =======================================================================
    # 5. LOCALIZATION — spatial baselines
    # =======================================================================
    wn, pipe_xy, G = build_geometry()
    sensors = list(p_nom.columns)
    sensor_xy = {s: np.array(wn.get_node(s).coordinates) for s in sensors}
    pipe_ids = list(pd.read_pickle(os.path.join(OUT_DIR, "sensitivity_matrix_peak.pkl")).index)
    true_pipes = l19["linkID"].tolist()
    missing = [p for p in true_pipes if p not in pipe_xy]
    assert not missing, f"missing geometry for {missing}"
    assert all(p in pipe_xy for p in pipe_ids), "candidate pipe missing geometry"

    # 5a. Random exact-match reference (median distance to a random candidate)
    rng = np.random.default_rng(SEED)
    dist_to_all = np.array([[np.linalg.norm(pipe_xy[p] - pipe_xy[q]) for q in pipe_ids] for p in true_pipes])
    random_exact = np.median(dist_to_all, axis=1)
    s_rand = localization_summary(random_exact)
    metrics += [
        metric_row("localization_baseline", "Random candidate (exact)", "905 candidate pipes; no SCADA input",
                   "median_error", s_rand["median"], s_rand["median_ci_low"], s_rand["median_ci_high"],
                   s_rand["n"], "m", "recomputed from L-TOWN.inp geometry", True,
                   "distance of true pipe to a uniformly random candidate"),
        metric_row("localization_baseline", "Random candidate (exact)", "905 candidate pipes; no SCADA input",
                   "mean_error", s_rand["mean"], s_rand["mean_ci_low"], s_rand["mean_ci_high"],
                   s_rand["n"], "m", "recomputed from L-TOWN.inp geometry", True, ""),
    ]

    for n_pick in (226, 905):
        mc_medians = []
        for _ in range(500):
            per_leak = []
            for row_d in dist_to_all:
                idx = rng.choice(len(pipe_ids), size=n_pick, replace=False)
                per_leak.append(np.median(row_d[idx]))
            mc_medians.append(np.median(per_leak))
        lo, hi = np.percentile(mc_medians, [2.5, 97.5])
        metrics.append(metric_row(
            "localization_baseline", f"Random subset n={n_pick}", f"{n_pick} sampled candidate pipes",
            "median_error", float(np.mean(mc_medians)), float(lo), float(hi), 19, "m",
            "Monte-Carlo recomputation from L-TOWN.inp geometry", True,
            "500 draws; 95% interval is across draws",
        ))
    # 5b. Nearest-sensor oracle lower bound
    near_err = [min(np.linalg.norm(pipe_xy[p] - sensor_xy[s]) for s in sensors) for p in true_pipes]
    s_near = localization_summary(near_err)
    metrics += [
        metric_row("localization_baseline", "Nearest pressure sensor (oracle)", "uses true pipe; lower bound",
                   "median_error", s_near["median"], s_near["median_ci_low"], s_near["median_ci_high"],
                   s_near["n"], "m", "recomputed from L-TOWN.inp geometry", True,
                   "oracle lower bound: how close the nearest sensor is to the true pipe"),
        metric_row("localization_baseline", "Nearest pressure sensor (oracle)", "uses true pipe; lower bound",
                   "mean_error", s_near["mean"], s_near["mean_ci_low"], s_near["mean_ci_high"],
                   s_near["n"], "m", "recomputed from L-TOWN.inp geometry", True, ""),
    ]

    # 5c. Graph-nearest-sensor oracle: choose sensor by pipe-length graph distance
    import networkx as nx
    graph_err = []
    for p in true_pipes:
        link = wn.get_link(p)
        ends = [link.start_node_name, link.end_node_name]
        best_sensor, best_dist = None, float("inf")
        for u in ends:
            d = nx.shortest_path_length(G, source=u, weight="weight")
            for s in sensors:
                if s in d and d[s] < best_dist:
                    best_dist, best_sensor = d[s], s
        graph_err.append(float(np.linalg.norm(pipe_xy[p] - sensor_xy[best_sensor])))
    s_graph = localization_summary(graph_err)
    metrics += [
        metric_row("localization_baseline", "Graph-nearest sensor (oracle)", "uses true pipe + pipe-length graph",
                   "median_error", s_graph["median"], s_graph["median_ci_low"], s_graph["median_ci_high"],
                   s_graph["n"], "m", "recomputed from L-TOWN.inp topology", True,
                   "oracle lower bound along the pipe-length graph"),
        metric_row("localization_baseline", "Graph-nearest sensor (oracle)", "uses true pipe + pipe-length graph",
                   "mean_error", s_graph["mean"], s_graph["mean_ci_low"], s_graph["mean_ci_high"],
                   s_graph["n"], "m", "recomputed from L-TOWN.inp topology", True, ""),
    ]

    # 5d. Top-k pressure-drop centroid (oracle-timed: uses the true leak start)
    pipe_xy_arr = np.array([pipe_xy[p] for p in pipe_ids])
    for horizon in (6, 24):
        for k in (1, 3, 5, 10):
            errs = []
            for _, leak in l19.iterrows():
                t_eval = min(leak["startTime"] + pd.Timedelta(hours=horizon), leak["endTime"])
                ti = p19.index.get_indexer([t_eval], method="nearest")[0]
                drop = drop19.iloc[ti].values
                top = np.argsort(drop)[::-1][:k]
                center = np.mean([sensor_xy[sensors[i]] for i in top], axis=0)
                pred_pipe = pipe_ids[int(np.argmin(np.linalg.norm(pipe_xy_arr - center, axis=1)))]
                errs.append(float(np.linalg.norm(pipe_xy[leak["linkID"]] - pipe_xy[pred_pipe])))
            s = localization_summary(errs)
            name = f"Top-{k} pressure-drop centroid @{horizon}h"
            metrics += [
                metric_row("localization_baseline", name, f"uses 2019 pressures at t=start+{horizon}h; true start time is known",
                           "median_error", s["median"], s["median_ci_low"], s["median_ci_high"],
                           s["n"], "m", "recomputed from 2019_SCADA_Pressures.csv", True,
                           "oracle-timed baseline (t_eval uses the true leak start)"),
                metric_row("localization_baseline", name, f"uses 2019 pressures at t=start+{horizon}h; true start time is known",
                           "mean_error", s["mean"], s["mean_ci_low"], s["mean_ci_high"],
                           s["n"], "m", "recomputed from 2019_SCADA_Pressures.csv", True, ""),
            ]
            loc_error_frames.append(pd.DataFrame({
                "method": name, "pipe": l19["linkID"].values, "type": l19["leakType"].values,
                "error_m": errs, "exact_top1": np.nan,
            }))

    # 5e. Global centroid (no per-leak signal)
    global_center = np.mean([sensor_xy[s] for s in sensors], axis=0)
    global_pred = pipe_ids[int(np.argmin(np.linalg.norm(pipe_xy_arr - global_center, axis=1)))]
    global_err = [float(np.linalg.norm(pipe_xy[p] - pipe_xy[global_pred])) for p in true_pipes]
    s_global = localization_summary(global_err)
    metrics += [
        metric_row("localization_baseline", "Global sensor centroid", "single location for every leak; no leak signal",
                   "median_error", s_global["median"], s_global["median_ci_low"], s_global["median_ci_high"],
                   s_global["n"], "m", "recomputed from L-TOWN.inp geometry", True,
                   f"always predicts pipe {global_pred}"),
        metric_row("localization_baseline", "Global sensor centroid", "single location for every leak; no leak signal",
                   "mean_error", s_global["mean"], s_global["mean_ci_low"], s_global["mean_ci_high"],
                   s_global["n"], "m", "recomputed from L-TOWN.inp geometry", True, ""),
    ]

    # =======================================================================
    # 6. LOSS ESTIMATOR — reproducible night-flow model + legacy comparison
    # =======================================================================
    est = pd.read_csv(os.path.join(AUDIT_DIR, "loss_estimator_metrics.csv")).iloc[0]
    est_daily = pd.read_csv(
        os.path.join(AUDIT_DIR, "loss_estimator_2019.csv"), parse_dates=["date"]
    )
    est_candidates = pd.read_csv(os.path.join(AUDIT_DIR, "loss_estimator_candidates.csv"))
    est_placebo = pd.read_csv(os.path.join(AUDIT_DIR, "loss_estimator_placebo.csv"))
    est_src = "outputs/audit/loss_estimator_2019.csv"
    est_model = f"Night-flow Huber ({est['selected_model']})"
    est_protocol = (
        f"{est['features']}; {est['family']} model selected by 2018 H2 daily MAE "
        f"({est['h2_mae_m3_h']:.2f} m3/h); single 2019 evaluation; "
        "calendar features rejected as non-physical"
    )

    # Inflow denominator: reservoir/transmission lines p227 + p235 (m3/h).
    # The 82-column SCADA demands file is smart-meter demand, not network inflow,
    # and must not be used as the loss-ratio denominator (the previous audit
    # version used it by mistake, which produced a non-physical 0.42%).
    flows19 = pd.read_csv(
        os.path.join(DATA_DIR, "2019_SCADA_Flows.csv"), sep=";", decimal=",",
        parse_dates=["Timestamp"], index_col="Timestamp", low_memory=False,
    )
    inflow_cols = ["p227", "p235"]
    mean_inflow_m3_h = float(flows19[inflow_cols].sum(axis=1).mean())
    annual_inflow = mean_inflow_m3_h * 8760.0

    annual_actual = float(est["annual_actual_m3"])
    annual_pred = float(est["annual_pred_m3"])
    actual_ratio = 100.0 * annual_actual / annual_inflow
    pred_ratio = 100.0 * annual_pred / annual_inflow

    metrics += [
        metric_row("loss", est_model, est_protocol,
                   "estimated_annual_loss", est["annual_pred_m3"], n=int(est["n_days"]),
                   unit="m3/year", source=est_src, traceable=True,
                   notes=est["protocol"]),
        metric_row("loss", est_model, est_protocol,
                   "actual_annual_loss", est["annual_actual_m3"], n=int(est["n_days"]),
                   unit="m3/year", source=est_src, traceable=True,
                   notes="ground truth from 2019_Leakages.csv"),
        metric_row("loss", est_model, est_protocol,
                   "annual_error_pct", est["annual_error_pct"], n=int(est["n_days"]),
                   unit="%", source=est_src, traceable=True,
                   notes=f"|pred-actual|/actual; pred {est['annual_pred_m3']:,.0f} vs "
                         f"actual {est['annual_actual_m3']:,.0f} m3"),
        metric_row("loss", est_model, est_protocol,
                   "daily_bias", est["bias_m3_h"], est["bias_ci_low"], est["bias_ci_high"],
                   int(est["n_days"]), "m3/h", est_src, True,
                   "night-window daily rate; negative = underestimates leakage"),
        metric_row("loss", est_model, est_protocol,
                   "daily_MAE", est["mae_m3_h"], est["mae_ci_low"], est["mae_ci_high"],
                   int(est["n_days"]), "m3/h", est_src, True),
        metric_row("loss", est_model, est_protocol,
                   "daily_RMSE", est["rmse_m3_h"], n=int(est["n_days"]), unit="m3/h",
                   source=est_src, traceable=True),
        metric_row("loss", est_model, est_protocol,
                   "loss_ratio_actual", actual_ratio, n=int(est["n_days"]),
                   unit="% of inflow", source=est_src, traceable=True,
                   notes=f"leakage / reservoir inflow (p227+p235); annual inflow "
                         f"{annual_inflow:,.0f} m3/year"),
        metric_row("loss", est_model, est_protocol,
                   "loss_ratio_predicted", pred_ratio, n=int(est["n_days"]),
                   unit="% of inflow", source=est_src, traceable=True,
                   notes="predicted leakage / reservoir inflow (p227+p235)"),
        metric_row("loss", est_model, est_protocol,
                   "H2_validation_MAE", est["h2_mae_m3_h"], n=None, unit="m3/h",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True,
                   notes="2018 H1 -> H2; only 2018 labels used for selection"),
        metric_row("loss", est_model, est_protocol,
                   "expanding_CV_MAE_min6m", est["cv_min6m_mae_m3_h"], n=None, unit="m3/h",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True,
                   notes="folds with >=6 months of history (matches full-year deployment refit)"),
    ]

    # 6a-bis. Seasonal experiment (rejected) + calendar placebo diagnostics
    seasonal = est_candidates[est_candidates["candidate"] == "flow+season"].iloc[0]
    seasonal_model = "Night-flow Huber (flow+season, REJECTED)"
    seasonal_protocol = (
        "calendar features; initially selected by the pre-registered 2018 H2 rule, "
        "then rejected after a placebo test showed the gain is not seasonality"
    )
    metrics += [
        metric_row("loss", seasonal_model, seasonal_protocol,
                   "estimated_annual_loss", seasonal["annual_pred_m3"], n=None,
                   unit="m3/year", source="outputs/audit/loss_estimator_candidates.csv",
                   traceable=True, notes="not used as the headline"),
        metric_row("loss", seasonal_model, seasonal_protocol,
                   "annual_error_pct", seasonal["annual_error_pct"], n=None, unit="%",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True,
                   notes="lower than flow-only, but rejected: non-seasonal 500/730-day "
                         "cycles match or beat it"),
        metric_row("loss", seasonal_model, seasonal_protocol,
                   "daily_MAE", seasonal["mae_2019_m3_h"], n=None, unit="m3/h",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True),
        metric_row("loss", seasonal_model, seasonal_protocol,
                   "H2_validation_MAE", seasonal["h2_mae_m3_h"], n=None, unit="m3/h",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True,
                   notes="best H2 MAE, but the expanding CV is ~2x worse than flow-only"),
    ]
    for _, p in est_placebo.iterrows():
        metrics.append(metric_row(
            "loss_placebo", p["model"], "calendar-feature placebo diagnostic",
            "annual_error_pct", p["annual_error_pct"], n=None, unit="%",
            source="outputs/audit/loss_estimator_placebo.csv", traceable=True,
            notes=f"H2 MAE {p['h2_mae_m3_h']:.2f} m3/h; 2019 MAE {p['mae_2019_m3_h']:.2f} m3/h",
        ))

    # 6a-ter. SCADA demand audit (why demands are not a headline input)
    # -----------------------------------------------------------------------
    demand_json_path = os.path.join(AUDIT_DIR, "demand_audit.json")
    demand_audit = None
    if os.path.exists(demand_json_path):
        with open(demand_json_path, "r", encoding="utf-8") as fh:
            demand_audit = json.load(fh)

    if demand_audit:
        d_full19 = demand_audit["water_balance"]["2019"]["full"]
        d_night19 = demand_audit["water_balance"]["2019"]["night"]
        d_full18 = demand_audit["water_balance"]["2018"]["full"]
        d_night18 = demand_audit["water_balance"]["2018"]["night"]
        d_feat = demand_audit["feature_test"]
        d_units = demand_audit["unit_evidence"]["2019"]
        unit_model = "SCADA demands (unit calibration)"
        unit_protocol = "empirical closure against mean(p227+p235) - leakage"
        metrics += [
            metric_row("demand_audit", unit_model, unit_protocol,
                       "scale_m3_h_per_file_unit",
                       demand_audit["unit_scale_m3_h_per_file_unit"], n=None,
                       unit="m3/h per unit", source="outputs/audit/demand_audit.csv",
                       traceable=True,
                       notes=f"scaled mean {d_units['scaled_demand_mean_m3_h']:.2f} vs "
                             f"inflow-leak {d_units['inflow_minus_leak_mean_m3_h']:.2f} m3/h"),
            metric_row("demand_audit", unit_model, unit_protocol,
                       "scaled_to_balance_ratio", d_units["scaled_to_balance_ratio"],
                       n=None, unit="ratio", source="outputs/audit/demand_audit.csv",
                       traceable=True, notes="2019; 1.0 within 0.1%"),
            metric_row("demand_audit", "SCADA demands (year invariance)",
                       "2018 vs 2019 5-minute demand profile",
                       "correlation_5min",
                       demand_audit["year_invariance"]["correlation_5min"], n=None,
                       unit="pearson r", source="outputs/audit/demand_audit.csv",
                       traceable=True,
                       notes="near-identical profile -> fixed synthetic demand, "
                             "not independent year-specific metering"),
            metric_row("demand_audit", "SCADA demands (signal vs leakage)",
                       "daily demand vs daily leakage",
                       "correlation_2019",
                       demand_audit["demand_leak_correlation_daily"]["2019"], n=None,
                       unit="pearson r", source="outputs/audit/demand_audit.csv",
                       traceable=True, notes="no leakage signal on its own"),
        ]

        bal_model = "Demand mass balance (full-day, CONDITIONAL/ORACLE)"
        bal_protocol = ("inflow(p227+p235) - scaled demand; uses demand truth; "
                        "storage cancels over a full day")
        for year, vals in (("2018", d_full18), ("2019", d_full19)):
            metrics += [
                metric_row("demand_audit", bal_model, bal_protocol,
                           f"annual_error_pct[{year}]", vals["annual_error_pct"],
                           n=vals["n_days"], unit="%",
                           source="outputs/audit/demand_balance_daily.csv",
                           traceable=True,
                           notes=f"pred {vals['annual_pred_m3']:,.0f} vs actual "
                                 f"{vals['annual_actual_m3']:,.0f} m3/year"),
                metric_row("demand_audit", bal_model, bal_protocol,
                           f"daily_MAE[{year}]", vals["mae_m3_h"],
                           n=vals["n_days"], unit="m3/h",
                           source="outputs/audit/demand_balance_daily.csv",
                           traceable=True,
                           notes=f"bias {vals['bias_m3_h']:+.2f} m3/h"),
            ]

        night_model = "Demand mass balance (night, BIASED)"
        night_protocol = ("inflow(p227+p235) - scaled demand on the 01:00-04:00 "
                          "window; tank refilling is not removed")
        for year, vals in (("2018", d_night18), ("2019", d_night19)):
            metrics += [
                metric_row("demand_audit", night_model, night_protocol,
                           f"annual_error_pct[{year}]", vals["annual_error_pct"],
                           n=vals["n_days"], unit="%",
                           source="outputs/audit/demand_balance_daily.csv",
                           traceable=True,
                           notes="night balance overstates leakage because the tank refills"),
                metric_row("demand_audit", night_model, night_protocol,
                           f"bias_m3_h[{year}]", vals["bias_m3_h"],
                           n=vals["n_days"], unit="m3/h",
                           source="outputs/audit/demand_balance_daily.csv",
                           traceable=True,
                           notes=f"MAE {vals['mae_m3_h']:.2f} m3/h"),
            ]

        feat_model = "Demand feature test (flow vs flow+demand)"
        feat_protocol = ("same 2018 H1 -> H2 selection; single 2019 evaluation; "
                         "demand is not allowed in the headline")
        metrics += [
            metric_row("demand_audit", feat_model, feat_protocol,
                       "delta_H2_MAE_from_adding_demand",
                       d_feat["delta_h2_mae_m3_h"], n=None, unit="m3/h",
                       source="outputs/audit/demand_candidates.csv", traceable=True,
                       notes=f"flow {d_feat['flow_h2_mae_m3_h']:.3f} -> "
                             f"{d_feat['flow_demand_h2_mae_m3_h']:.3f} m3/h"),
            metric_row("demand_audit", feat_model, feat_protocol,
                       "delta_2019_MAE_from_adding_demand",
                       d_feat["delta_mae_2019_m3_h"], n=None, unit="m3/h",
                       source="outputs/audit/demand_candidates.csv", traceable=True,
                       notes=f"flow {d_feat['flow_mae_2019_m3_h']:.3f} -> "
                             f"{d_feat['flow_demand_mae_2019_m3_h']:.3f} m3/h"),
            metric_row("demand_audit", feat_model, feat_protocol,
                       "demand_only_annual_error", d_feat["demand_only_annual_error_pct"],
                       n=None, unit="%", source="outputs/audit/demand_candidates.csv",
                       traceable=True, notes="demand alone is not a leakage model"),
            metric_row("demand_audit", "Storage mechanism check (T1, 2018)",
                       "5-minute residual with/without tank dV/dt",
                       "abs_residual_with_storage",
                       demand_audit["storage_term_2018"]["abs_residual_with_storage_m3_h"],
                       n=None, unit="m3/h", source="outputs/audit/demand_audit.csv",
                       traceable=True,
                       notes=f"without storage "
                             f"{demand_audit['storage_term_2018']['abs_residual_no_storage_m3_h']:.2f}; "
                             "2019 has no level file, so night balance stays biased"),
        ]

    # 6b. Legacy saved artifact (the only loss artifact in the repo before this audit)
    vol_path = os.path.join(OUT_DIR, "2019_leak_volume_estimation.csv")
    vol = pd.read_csv(vol_path, parse_dates=["Timestamp"]).sort_values("Timestamp")
    actual = vol["actual_m3_h"].to_numpy(dtype=float)
    pred = vol["pred_m3_h"].to_numpy(dtype=float)
    resid = pred - actual
    legacy_bias = float(resid.mean())
    legacy_mae = float(np.abs(resid).mean())
    legacy_rmse = float(np.sqrt((resid ** 2).mean()))
    legacy_bias_lo, legacy_bias_hi = bootstrap_ci(resid, np.mean)
    legacy_mae_lo, legacy_mae_hi = bootstrap_ci(np.abs(resid), np.mean)
    legacy_annual_actual = float(actual.sum())
    legacy_annual_pred = float(pred.sum())

    legacy_actual_ratio = 100.0 * legacy_annual_actual / annual_inflow
    legacy_pred_ratio = 100.0 * legacy_annual_pred / annual_inflow

    legacy_src = "outputs/2019_leak_volume_estimation.csv"
    legacy_model = "Legacy saved artifact (superseded)"
    metrics += [
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "estimated_annual_loss", legacy_annual_pred, n=len(vol), unit="m3/year",
                   source=legacy_src, traceable=True,
                   notes="predicted 435,929 m3/yr vs 529,998 from the documented flow-only method"),
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "actual_annual_loss", legacy_annual_actual, n=len(vol), unit="m3/year",
                   source=legacy_src, traceable=True,
                   notes="ground truth from 2019_Leakages.csv"),
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "hourly_bias", legacy_bias, legacy_bias_lo, legacy_bias_hi, len(vol),
                   "m3/h", legacy_src, True, "negative = model underestimates leakage"),
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "hourly_MAE", legacy_mae, legacy_mae_lo, legacy_mae_hi, len(vol),
                   "m3/h", legacy_src, True),
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "hourly_RMSE", legacy_rmse, n=len(vol), unit="m3/h", source=legacy_src),
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "loss_ratio_predicted", legacy_pred_ratio, n=len(vol), unit="% of inflow",
                   source=legacy_src, traceable=True,
                   notes=f"annual inflow {annual_inflow:,.0f} m3/year (p227+p235)"),
        metric_row("loss", legacy_model, "saved 2019 hourly artifact; no writer in repo",
                   "loss_ratio_actual", legacy_actual_ratio, n=len(vol), unit="% of inflow",
                   source=legacy_src, traceable=True,
                   notes="not comparable to municipal NRW percentages"),
    ]

    # 6c. Flow-only reproduction: shows where the dashboard's 17.11 / 18.92 came from
    flow_row = est_candidates[est_candidates["candidate"] == "flow"].iloc[0]
    metrics += [
        metric_row("loss", "Night-flow Huber (flow-only reproduction)",
                   "documented original method (night flow residual only); refit on 2018",
                   "hourly_MAE", flow_row["mae_2019_m3_h"], n=None, unit="m3/h",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True,
                   notes="matches the old dashboard's 17.11 m3/h estimator-error claim"),
        metric_row("loss", "Night-flow Huber (flow-only reproduction)",
                   "documented original method (night flow residual only); refit on 2018",
                   "annual_error_pct", flow_row["annual_error_pct"], n=None, unit="%",
                   source="outputs/audit/loss_estimator_candidates.csv", traceable=True,
                   notes="matches the old dashboard's 18.92% estimator-error claim"),
        metric_row("loss", "Legacy dashboard claim", "dashboard claim audit",
                   "dashboard_18.92_percent", 18.92, n=None, unit="%",
                   source="app.py (hardcoded)", traceable=False,
                   notes="not stored in the saved CSV; reproducible only via the documented "
                         "flow-only method above (18.95%), not from 2019_leak_volume_estimation.csv"),
        metric_row("loss", "Legacy dashboard claim", "dashboard claim audit",
                   "dashboard_MAE_17.11", 17.11, n=None, unit="m3/h",
                   source="app.py (hardcoded)", traceable=False,
                   notes="saved CSV gives 25.47 m3/h; flow-only reproduction gives 17.13 m3/h"),
    ]

    # Comparison table (wide, one row per estimator)
    comparison = pd.DataFrame([
        {
            "model": "Legacy saved artifact (superseded)",
            "source": legacy_src,
            "annual_actual_m3": round(legacy_annual_actual, 1),
            "annual_pred_m3": round(legacy_annual_pred, 1),
            "annual_error_pct": round(100.0 * abs(legacy_annual_pred - legacy_annual_actual)
                                      / legacy_annual_actual, 4),
            "bias_m3_h": round(legacy_bias, 4),
            "mae_m3_h": round(legacy_mae, 4),
            "model_selection": "none recorded",
        },
        {
            "model": "Night-flow Huber (flow-only reproduction)",
            "source": "outputs/audit/loss_estimator_candidates.csv",
            "annual_actual_m3": round(annual_actual, 1),
            "annual_pred_m3": round(float(flow_row["annual_pred_m3"]), 1),
            "annual_error_pct": round(float(flow_row["annual_error_pct"]), 4),
            "bias_m3_h": round(float(flow_row["bias_2019_m3_h"]), 4),
            "mae_m3_h": round(float(flow_row["mae_2019_m3_h"]), 4),
            "model_selection": "documented original method; refit on 2018",
        },
        {
            "model": "Night-flow Huber (flow-only, HEADLINE)",
            "source": est_src,
            "annual_actual_m3": round(annual_actual, 1),
            "annual_pred_m3": round(annual_pred, 1),
            "annual_error_pct": round(float(est["annual_error_pct"]), 4),
            "bias_m3_h": round(float(est["bias_m3_h"]), 4),
            "mae_m3_h": round(float(est["mae_m3_h"]), 4),
            "model_selection": "lowest 2018 H2 daily MAE among physical models; "
                               "calendar features excluded (disclosed amendment)",
        },
        {
            "model": "Night-flow Huber (flow+season, REJECTED)",
            "source": "outputs/audit/loss_estimator_candidates.csv",
            "annual_actual_m3": round(annual_actual, 1),
            "annual_pred_m3": round(float(seasonal["annual_pred_m3"]), 1),
            "annual_error_pct": round(float(seasonal["annual_error_pct"]), 4),
            "bias_m3_h": round(float(seasonal["bias_2019_m3_h"]), 4),
            "mae_m3_h": round(float(seasonal["mae_2019_m3_h"]), 4),
            "model_selection": "best H2 MAE but rejected: non-seasonal 500/730-day "
                               "cycles match or beat it (calendar/leak-age artifact)",
        },
    ])
    if demand_audit:
        d_full19 = demand_audit["water_balance"]["2019"]["full"]
        comparison = pd.concat([
            comparison,
            pd.DataFrame([{
                "model": "Demand mass balance (full-day, CONDITIONAL/ORACLE)",
                "source": "outputs/audit/demand_balance_daily.csv",
                "annual_actual_m3": round(d_full19["annual_actual_m3"], 1),
                "annual_pred_m3": round(d_full19["annual_pred_m3"], 1),
                "annual_error_pct": round(d_full19["annual_error_pct"], 4),
                "bias_m3_h": round(d_full19["bias_m3_h"], 4),
                "mae_m3_h": round(d_full19["mae_m3_h"], 4),
                "model_selection": "accounting identity using demand truth; reported only "
                                   "as a conditional/oracle upper bound, not deployable "
                                   "as an independent model",
            }]),
        ], ignore_index=True)
    comparison.to_csv(os.path.join(AUDIT_DIR, "loss_comparison.csv"),
                      index=False, encoding="utf-8-sig")

    # Bias sensitivity: annual loss estimate if the true annual bias is +-20% of
    # the observed annual gap. Diagnostic only: it uses the 2019 labels.
    sensitivity_rows = []
    observed_gap = annual_pred - annual_actual
    for factor in (0.8, 1.0, 1.2):
        corrected_annual = annual_pred - factor * observed_gap
        corrected_ratio = 100.0 * corrected_annual / annual_inflow
        sensitivity_rows.append({
            "scenario": f"annual gap x {factor:.1f}",
            "assumed_hourly_bias_m3_h": round(factor * observed_gap / 8760.0, 3),
            "corrected_annual_loss_m3": round(corrected_annual, 1),
            "corrected_loss_ratio_pct": round(corrected_ratio, 4),
        })
    metrics += [
        metric_row("loss_sensitivity", est_model, r["scenario"],
                   "corrected_annual_loss", r["corrected_annual_loss_m3"], n=None, unit="m3/year",
                   source=est_src, traceable=True,
                   notes=f"assumed bias {r['assumed_hourly_bias_m3_h']:.2f} m3/h; "
                         f"loss ratio {r['corrected_loss_ratio_pct']:.3f}%")
        for r in sensitivity_rows
    ]

    # =======================================================================
    # Write artifacts
    # =======================================================================
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(AUDIT_DIR, "metrics.csv"), index=False, encoding="utf-8-sig")

    delay_df = pd.concat(detection_delay_frames, ignore_index=True)
    delay_df["startTime"] = pd.to_datetime(delay_df["startTime"], errors="coerce")
    delay_df["alarmTime"] = pd.to_datetime(delay_df["alarmTime"], errors="coerce")
    delay_df.to_csv(os.path.join(AUDIT_DIR, "detection_delay.csv"), index=False, encoding="utf-8-sig")

    delay_summary_rows = []
    for detector, g in delay_df.groupby("detector"):
        s = describe(g["delay_h"])
        delay_summary_rows.append({"detector": detector, **{k: round(v, 3) for k, v in s.items()}})
    pd.DataFrame(delay_summary_rows).to_csv(
        os.path.join(AUDIT_DIR, "delay_distribution.csv"), index=False, encoding="utf-8-sig"
    )

    pd.concat(loc_error_frames, ignore_index=True).to_csv(
        os.path.join(AUDIT_DIR, "localization_errors.csv"), index=False, encoding="utf-8-sig"
    )

    loc_rows = []
    for name, s in loc_summary.items():
        loc_rows.append({
            "method": name,
            **{k: round(v, 3) for k, v in s.items()},
            "boot_median_ci_low": round(s["median_ci_low"], 3),
            "boot_median_ci_high": round(s["median_ci_high"], 3),
            "boot_mean_ci_low": round(s["mean_ci_low"], 3),
            "boot_mean_ci_high": round(s["mean_ci_high"], 3),
        })
    pd.DataFrame(loc_rows).to_csv(
        os.path.join(AUDIT_DIR, "localization_metrics.csv"), index=False, encoding="utf-8-sig"
    )

    pd.DataFrame([{
        "model": est_model,
        "selected_model": est["selected_model"],
        "features": est["features"],
        "h2_mae_m3_h": round(float(est["h2_mae_m3_h"]), 4),
        "cv_min6m_mae_m3_h": round(float(est["cv_min6m_mae_m3_h"]), 4),
        "bias_m3_h": round(float(est["bias_m3_h"]), 4),
        "bias_ci_low": round(float(est["bias_ci_low"]), 4),
        "bias_ci_high": round(float(est["bias_ci_high"]), 4),
        "mae_m3_h": round(float(est["mae_m3_h"]), 4),
        "mae_ci_low": round(float(est["mae_ci_low"]), 4),
        "mae_ci_high": round(float(est["mae_ci_high"]), 4),
        "rmse_m3_h": round(float(est["rmse_m3_h"]), 4),
        "annual_actual_m3": round(annual_actual, 1),
        "annual_pred_m3": round(annual_pred, 1),
        "annual_error_pct": round(float(est["annual_error_pct"]), 4),
        "annual_demand_m3": round(annual_inflow, 1),
        "annual_inflow_m3": round(annual_inflow, 1),
        "inflow_definition": "reservoir/transmission lines p227 + p235 (m3/h mean x 8760); SCADA demands file is smart-meter demand, not inflow",
        "actual_loss_ratio_pct": round(actual_ratio, 4),
        "pred_loss_ratio_pct": round(pred_ratio, 4),
        "n_days": int(est["n_days"]),
        "source_artifact": est_src,
    }]).to_csv(os.path.join(AUDIT_DIR, "loss_metrics.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(sensitivity_rows).to_csv(
        os.path.join(AUDIT_DIR, "loss_sensitivity.csv"), index=False, encoding="utf-8-sig"
    )

    # Machine-readable manifest for the dashboard
    payload = {
        "schema_version": 1,
        "project": "AquaGuard AI",
        "generated_at": generated_at,
        "generator": "src/results_audit.py",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "protocol": {
            "calibration": CALIBRATION_LABEL,
            "test": TEST_LABEL,
            "n_test_leaks": int(len(l19)),
            "n_test_abrupt": int((l19["leakType"] == "abrupt").sum()),
            "n_test_incipient": int((l19["leakType"] == "incipient").sum()),
            "candidate_pipes": int(len(pipe_ids)),
            "sensors": int(len(sensors)),
            "blind_test_status": "UNVERIFIED: no timestamped single-shot log; "
                                 "valid only if the model was not revised after 2019 results were seen",
            "inflow_definition": "network inflow = mean of (p227 + p235) in 2019_SCADA_Flows.csv "
                                 "(m3/h) x 8760; the 82-column SCADA demands file is smart-meter "
                                 "demand, not inflow, and is not a valid loss denominator",
            "annual_inflow_m3": round(annual_inflow, 1),
        },
        "key_results": {
            "dual_channel": {
                "alarms_6h": dual_rows["6h"]["n_alarms"],
                "alarms_24h": dual_rows["24h"]["n_alarms"],
                "alarms_7d": dual_rows["7d"]["n_alarms"],
                "recall_6h": dual_rows["6h"]["recall"],
                "recall_24h": dual_rows["24h"]["recall"],
                "recall_7d": dual_rows["7d"]["recall"],
                "precision_24h": dual_rows["24h"]["precision"],
                "precision_7d": dual_rows["7d"]["precision"],
                "median_delay_h": dd["median"],
                "delay_iqr_h": [dd["q1"], dd["q3"]],
                "delay_p90_h": dd["p90"],
                "delay_max_h": dd["max"],
            },
            "z_only": {"threshold": z_best},
            "threshold_sensitivity": {
                "selected_dual": {"z_fast": zf, "z_slow": zs},
                "dual_recall_6h_range": [
                    min(r["recall_6h"] for r in dual_sensitivity),
                    max(r["recall_6h"] for r in dual_sensitivity),
                ],
                "dual_recall_24h_range": [
                    min(r["recall_24h"] for r in dual_sensitivity),
                    max(r["recall_24h"] for r in dual_sensitivity),
                ],
                "dual_recall_7d_range": [
                    min(r["recall_7d"] for r in dual_sensitivity),
                    max(r["recall_7d"] for r in dual_sensitivity),
                ],
                "note": "Ranges are across the 9 threshold pairs that were candidates "
                        "during 2018 H2 calibration; they are not confidence intervals.",
            },
            "operating_modes": [
                {
                    "cooldown_h": r["cooldown_h"],
                    "role": r["role"],
                    "alarms": r["alarms"],
                    "recall_6h": r["recall_6h"],
                    "recall_24h": r["recall_24h"],
                    "recall_7d": r["recall_7d"],
                    "precision_7d": r["precision_7d"],
                    "median_delay_h": r["median_delay_h"],
                    "p90_delay_h": r["p90_delay_h"],
                    "random_recall_24h_mean": r["random_recall_24h_mean"],
                    "excess_recall_24h": r["excess_recall_24h"],
                    "random_p_value_24h": r["random_p_value_24h"],
                }
                for r in operating_modes
            ],
            "random_baseline_note": "Uniformly random alarms with the same count as each "
                                    "operating mode, 300 trials, seed 42. Most of the "
                                    "recall gain from shorter cooldowns is the extra alarm "
                                    "count: excess over random is ~19-21 pp and only "
                                    "marginally significant at 24h.",
            "fast_mode": {
                "cooldown_h": fast_mode["cooldown_h"],
                "alarms": fast_mode["alarms"],
                "recall_6h": fast_mode["recall_6h"],
                "recall_24h": fast_mode["recall_24h"],
                "recall_7d": fast_mode["recall_7d"],
                "precision_7d": fast_mode["precision_7d"],
                "median_delay_h": fast_mode["median_delay_h"],
                "random_recall_24h_mean": fast_mode["random_recall_24h_mean"],
                "excess_recall_24h": fast_mode["excess_recall_24h"],
                "random_p_value_24h": fast_mode["random_p_value_24h"],
                "precision_cost_vs_baseline": [
                    base_mode["precision_7d"], fast_mode["precision_7d"]
                ],
                "note": "Cooldown is a post-processing policy, not a fitted parameter. "
                        "2018 H2 has only two new leaks (both detected >24h at every "
                        "cooldown), so no 2018 label can select a cooldown; the full "
                        "Pareto front is reported instead of a tuned single point. "
                        "Much of the fast-mode recall gain is explained by raising ~3x "
                        "more alarms; compare against random_recall_24h_mean.",
            },
            "localization": {
                name: {
                    "median_error_m": round(s["median"], 2),
                    "median_ci95_m": [round(s["median_ci_low"], 2), round(s["median_ci_high"], 2)],
                    "mean_error_m": round(s["mean"], 2),
                    "p90_error_m": round(s["p90"], 2),
                    "max_error_m": round(s["max"], 2),
                }
                for name, s in loc_summary.items()
            },
            "loss": {
                "model": est_model,
                "selected_model": est["selected_model"],
                "features": est["features"],
                "protocol": est["protocol"],
                "h2_mae_m3_h": round(float(est["h2_mae_m3_h"]), 4),
                "cv_min6m_mae_m3_h": round(float(est["cv_min6m_mae_m3_h"]), 4),
                "annual_actual_m3": round(annual_actual, 1),
                "annual_pred_m3": round(annual_pred, 1),
                "annual_error_pct": round(float(est["annual_error_pct"]), 4),
                "bias_m3_h": round(float(est["bias_m3_h"]), 3),
                "bias_ci95_m3_h": [round(float(est["bias_ci_low"]), 3),
                                   round(float(est["bias_ci_high"]), 3)],
                "mae_m3_h": round(float(est["mae_m3_h"]), 3),
                "mae_ci95_m3_h": [round(float(est["mae_ci_low"]), 3),
                                  round(float(est["mae_ci_high"]), 3)],
                "actual_loss_ratio_pct": round(actual_ratio, 4),
                "pred_loss_ratio_pct": round(pred_ratio, 4),
                "annual_inflow_m3": round(annual_inflow, 1),
                "inflow_definition": "mean(p227 + p235) x 8760 (m3/year)",
                "protocol_amendment": True,
                "seasonal_rejected": True,
                "source_artifact": est_src,
            },
            "loss_seasonal_experiment": {
                "model": "Night-flow Huber (flow+season, REJECTED)",
                "annual_pred_m3": round(float(seasonal["annual_pred_m3"]), 1),
                "annual_error_pct": round(float(seasonal["annual_error_pct"]), 4),
                "mae_m3_h": round(float(seasonal["mae_2019_m3_h"]), 4),
                "h2_mae_m3_h": round(float(seasonal["h2_mae_m3_h"]), 4),
                "rejected": True,
                "reason": "non-seasonal 500-day/730-day cycles match or beat the 365-day "
                          "terms on 2019, so the gain is a calendar/leak-age proxy, not "
                          "seasonality; the seasonal CV is ~2x worse than flow-only",
                "source_artifact": "outputs/audit/loss_estimator_placebo.csv",
            },
            "loss_placebo": [
                {
                    "model": p["model"],
                    "h2_mae_m3_h": round(float(p["h2_mae_m3_h"]), 4),
                    "mae_2019_m3_h": round(float(p["mae_2019_m3_h"]), 4),
                    "annual_error_pct": round(float(p["annual_error_pct"]), 4),
                }
                for _, p in est_placebo.iterrows()
            ],
            "loss_legacy": {
                "model": legacy_model,
                "annual_pred_m3": round(legacy_annual_pred, 1),
                "annual_actual_m3": round(legacy_annual_actual, 1),
                "annual_error_pct": round(
                    100.0 * abs(legacy_annual_pred - legacy_annual_actual) / legacy_annual_actual, 4
                ),
                "bias_m3_h": round(legacy_bias, 3),
                "mae_m3_h": round(legacy_mae, 3),
                "source_artifact": legacy_src,
                "note": "superseded; no writer exists in the repo for this file",
            },
            "loss_flow_only_reproduction": {
                "annual_pred_m3": round(float(flow_row["annual_pred_m3"]), 1),
                "annual_error_pct": round(float(flow_row["annual_error_pct"]), 4),
                "bias_m3_h": round(float(flow_row["bias_2019_m3_h"]), 3),
                "mae_m3_h": round(float(flow_row["mae_2019_m3_h"]), 3),
                "source_artifact": "outputs/audit/loss_estimator_candidates.csv",
                "note": "reproduces the old dashboard's 17.11 m3/h and 18.92% estimator-error "
                        "claims from a documented method; the saved CSV itself does not contain them",
            },
            "demand_audit": ({
                "unit_scale_m3_h_per_file_unit": demand_audit["unit_scale_m3_h_per_file_unit"],
                "scaled_demand_mean_m3_h_2019":
                    demand_audit["unit_evidence"]["2019"]["scaled_demand_mean_m3_h"],
                "inflow_minus_leak_mean_m3_h_2019":
                    demand_audit["unit_evidence"]["2019"]["inflow_minus_leak_mean_m3_h"],
                "scaled_to_balance_ratio_2019":
                    demand_audit["unit_evidence"]["2019"]["scaled_to_balance_ratio"],
                "year_correlation_5min": demand_audit["year_invariance"]["correlation_5min"],
                "demand_leak_corr_2019":
                    demand_audit["demand_leak_correlation_daily"]["2019"],
                "full_day_balance_2019": {
                    "annual_pred_m3": round(demand_audit["water_balance"]["2019"]["full"]["annual_pred_m3"], 1),
                    "annual_actual_m3": round(demand_audit["water_balance"]["2019"]["full"]["annual_actual_m3"], 1),
                    "annual_error_pct": round(demand_audit["water_balance"]["2019"]["full"]["annual_error_pct"], 4),
                    "mae_m3_h": round(demand_audit["water_balance"]["2019"]["full"]["mae_m3_h"], 4),
                    "bias_m3_h": round(demand_audit["water_balance"]["2019"]["full"]["bias_m3_h"], 4),
                },
                "full_day_balance_2018": {
                    "annual_error_pct": round(demand_audit["water_balance"]["2018"]["full"]["annual_error_pct"], 4),
                    "mae_m3_h": round(demand_audit["water_balance"]["2018"]["full"]["mae_m3_h"], 4),
                },
                "night_balance_2019": {
                    "annual_error_pct": round(demand_audit["water_balance"]["2019"]["night"]["annual_error_pct"], 4),
                    "bias_m3_h": round(demand_audit["water_balance"]["2019"]["night"]["bias_m3_h"], 4),
                    "mae_m3_h": round(demand_audit["water_balance"]["2019"]["night"]["mae_m3_h"], 4),
                },
                "night_balance_2018": {
                    "annual_error_pct": round(demand_audit["water_balance"]["2018"]["night"]["annual_error_pct"], 4),
                    "bias_m3_h": round(demand_audit["water_balance"]["2018"]["night"]["bias_m3_h"], 4),
                },
                "storage_2018": demand_audit["storage_term_2018"],
                "feature_test": demand_audit["feature_test"],
                "headline_uses_demand": False,
                "loss_ratio_denominator_uses_demand": False,
                "verdict": demand_audit["decision"],
                "caveats": demand_audit["caveats"],
                "source_artifact": "outputs/audit/demand_audit.csv",
            } if demand_audit else None),
        },
        "artifacts": {
            "metrics": "outputs/audit/metrics.csv",
            "detection_delay": "outputs/audit/detection_delay.csv",
            "delay_distribution": "outputs/audit/delay_distribution.csv",
            "localization_metrics": "outputs/audit/localization_metrics.csv",
            "localization_errors": "outputs/audit/localization_errors.csv",
            "loss_metrics": "outputs/audit/loss_metrics.csv",
            "loss_sensitivity": "outputs/audit/loss_sensitivity.csv",
            "loss_comparison": "outputs/audit/loss_comparison.csv",
            "loss_estimator_2019": "outputs/audit/loss_estimator_2019.csv",
            "loss_estimator_metrics": "outputs/audit/loss_estimator_metrics.csv",
            "loss_estimator_candidates": "outputs/audit/loss_estimator_candidates.csv",
            "loss_estimator_placebo": "outputs/audit/loss_estimator_placebo.csv",
            "loss_estimator_model": "outputs/audit/loss_estimator_model.json",
            "detection_operating_modes": "outputs/audit/detection_operating_modes.csv",
            "detection_threshold_sensitivity": "outputs/audit/detection_threshold_sensitivity.csv",
            "detection_threshold_sensitivity_z": "outputs/audit/detection_threshold_sensitivity_z.csv",
            "demand_audit": "outputs/audit/demand_audit.csv",
            "demand_audit_json": "outputs/audit/demand_audit.json",
            "demand_balance_daily": "outputs/audit/demand_balance_daily.csv",
            "demand_candidates": "outputs/audit/demand_candidates.csv",
        },
        "unsupported_dashboard_claims": [
            "Dual-Channel Tier-2 precision 83.3%-100%: no saved alarm set or artifact supports this range",
            "0-1 false alarms/year: not traceable to any saved artifact; every operating mode produces >=45 alarms in 2019",
            "Localization median 549.8 m: not reproduced by any saved report",
            "Random baseline 965.2 m over ~226 pipes: candidate set is 905 pipes; reproduced random median is 925.8 m",
            "Annual loss 18.92% and MAE 17.11 m3/h: the saved CSV gives 25.47 m3/h and a 33.3% annual error; "
            "the 17.11/18.92 pair is reproducible only via the documented flow-only method (17.13 / 18.95%)",
        ],
        "metrics_count": int(len(metrics_df)),
    }
    with open(os.path.join(AUDIT_DIR, "results_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    write_markdown_report(metrics_df, delay_df, loc_summary, sensitivity_rows, payload)
    print(f"Audit complete -> {AUDIT_DIR}")
    print(f"  metrics.csv ({len(metrics_df)} rows)")
    print(f"  results_manifest.json")
    print(f"  RESULTS_AUDIT.md")


def write_markdown_report(metrics_df, delay_df, loc_summary, sensitivity_rows, payload) -> None:
    lines = []
    lines.append("# AquaGuard AI — Results Audit\n")
    lines.append(f"Generated: **{payload['generated_at']}** by `src/results_audit.py`\n")
    lines.append(
        "This file is generated from saved artifacts. Every number below is either "
        "recomputed here or explicitly flagged as **not traceable**.\n"
    )
    lines.append("## Protocol\n")
    lines.append(f"- Calibration: {payload['protocol']['calibration']}")
    lines.append(f"- Test: {payload['protocol']['test']}")
    lines.append(
        f"- Test set: {payload['protocol']['n_test_leaks']} leaks "
        f"({payload['protocol']['n_test_abrupt']} abrupt, {payload['protocol']['n_test_incipient']} incipient)"
    )
    lines.append(f"- Candidate pipes: {payload['protocol']['candidate_pipes']}")
    lines.append(
        "- **Single-shot status:** UNVERIFIED. Artifacts contain no timestamped freeze/evaluation log. "
        "The 2019 test is valid only if the model and thresholds were frozen before 2019 was scored.\n"
    )

    lines.append("## Key results\n")
    k = payload["key_results"]["dual_channel"]
    det = metrics_df[metrics_df["model"] == "Dual-Channel"].set_index("metric")
    lines.append("### Detection (Dual-Channel, 2018-supervised)\n")
    lines.append("| Metric | Value | 95% CI | n |")
    lines.append("|---|---|---|---|")
    for label, metric in (("Recall @6h", "recall@6h"), ("Recall @24h", "recall@24h"),
                          ("Recall @7d", "recall@7d"), ("Precision @24h", "precision@24h"),
                          ("Precision @7d", "precision@7d")):
        r = det.loc[metric]
        val = f"{100*r['value']:.1f}% ({int(round(r['value']*r['n']))}/{int(r['n'])})"
        ci = f"{100*r['ci95_low']:.1f}%–{100*r['ci95_high']:.1f}%"
        lines.append(f"| {label} | {val} | {ci} | {int(r['n'])} |")
    r = det.loc["median_detection_delay"]
    lines.append(
        f"| Median detection delay | {r['value']:.1f} h | "
        f"bootstrap {r['ci95_low']:.1f}–{r['ci95_high']:.1f} h | {int(r['n'])} |"
    )
    lines.append(
        f"| Delay IQR / P90 / max | {k['delay_iqr_h'][0]:.1f}–{k['delay_iqr_h'][1]:.1f} / "
        f"{k['delay_p90_h']:.1f} / {k['delay_max_h']:.1f} h | — | 18 |\n"
    )
    lines.append(
        "> **Read this first:** 94.7% is recall *within 7 days*, not a fast-detection claim. "
        "Within 24 hours the same detector recovers only 36.8% of the 19 real leaks.\n"
    )
    ts = payload["key_results"]["threshold_sensitivity"]
    lines.append(
        f"Across the 9 threshold pairs considered during 2018 H2 calibration, 2019 "
        f"recall@24h ranges **{100*ts['dual_recall_24h_range'][0]:.1f}%–"
        f"{100*ts['dual_recall_24h_range'][1]:.1f}%** and recall@7d ranges "
        f"**{100*ts['dual_recall_7d_range'][0]:.1f}%–"
        f"{100*ts['dual_recall_7d_range'][1]:.1f}%**. "
        "This is threshold-selection sensitivity, not a confidence interval.\n"
    )

    modes = payload["key_results"]["operating_modes"]
    fast = payload["key_results"]["fast_mode"]
    base = next(m for m in modes if m["cooldown_h"] == 120)
    lines.append("#### Alarm cooldown / operating modes\n")
    lines.append("| Cooldown | Alarms | Recall @6h | Recall @24h | Random @24h | Excess | p | Precision @7d | Median delay |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in modes:
        marker = " (fast)" if m["cooldown_h"] == fast["cooldown_h"] else (
            " (baseline)" if m["cooldown_h"] == 120 else "")
        lines.append(
            f"| {m['cooldown_h']} h{marker} | {m['alarms']} | {100*m['recall_6h']:.1f}% | "
            f"{100*m['recall_24h']:.1f}% | {100*m['random_recall_24h_mean']:.1f}% | "
            f"{100*m['excess_recall_24h']:+.1f} pp | {m['random_p_value_24h']:.3f} | "
            f"{100*m['precision_7d']:.1f}% | {m['median_delay_h']:.1f} h |"
        )
    lines.append("")
    lines.append(
        f"> Cooldown is **post-processing**, not a model retrain, and it is **not selected "
        f"on 2018 labels**: 2018 H2 has only two new leaks and both are detected later than "
        f"24 h at every cooldown. The 24 h fast mode raises recall@24h from "
        f"{100*base['recall_24h']:.1f}% to {100*fast['recall_24h']:.1f}% and cuts median "
        f"delay from {base['median_delay_h']:.1f} h to {fast['median_delay_h']:.1f} h, "
        f"but precision@7d drops from {100*base['precision_7d']:.1f}% to "
        f"{100*fast['precision_7d']:.1f}%.\n"
    )
    lines.append(
        "> **Random-alarm control:** the *Random @24h* column is the mean recall of 300 "
        "uniformly random alarm sets with the same alarm count and the same matching rule. "
        "A large part of the fast-mode gain is simply raising ~3x more alarms: excess over "
        "random ranges from ~+8 to +21 pp and is only clearly significant at the longer "
        "cooldowns (at 24 h p=0.023; at 6 h p=0.306, not significant). "
        "The full front is the honest deliverable; no single cooldown is claimed to be "
        "universally best.\n"
    )

    lines.append("### Localization: saved models vs stronger baselines\n")
    lines.append("| Method | Median | 95% bootstrap CI | Mean | P90 | Max |")
    lines.append("|---|---|---|---|---|---|")
    loc_all = metrics_df[
        metrics_df["section"].isin(["localization", "localization_baseline"])
        & (metrics_df["metric"] == "median_error")
    ].dropna(subset=["value"]).sort_values("value")
    for _, row in loc_all.iterrows():
        p90 = metrics_df[(metrics_df["model"] == row["model"]) & (metrics_df["metric"] == "p90_error")]["value"]
        mx = metrics_df[(metrics_df["model"] == row["model"]) & (metrics_df["metric"] == "max_error")]["value"]
        mean = metrics_df[(metrics_df["model"] == row["model"]) & (metrics_df["metric"] == "mean_error")]["value"]
        p90_txt = f"{p90.iloc[0]:.1f} m" if len(p90) else "—"
        max_txt = f"{mx.iloc[0]:.1f} m" if len(mx) else "—"
        mean_txt = f"{mean.iloc[0]:.1f} m" if len(mean) else "—"
        ci_low = row["ci95_low"]
        ci_high = row["ci95_high"]
        ci_txt = f"{ci_low:.1f}–{ci_high:.1f} m" if pd.notna(ci_low) and pd.notna(ci_high) else "—"
        lines.append(
            f"| {row['model']} | {row['value']:.1f} m | {ci_txt} | "
            f"{mean_txt} | {p90_txt} | {max_txt} |"
        )
    lines.append("")
    lines.append(
        "> **Provenance gap:** the Unified and MultiScaleSTGCN_V2 localization reports "
        "(`unified_2019_report.csv`, `v2_stgcn_2019_report.csv`) have no generator script in "
        "the repository, so they cannot be re-derived here. The `MultiScaleSTGCN_V2 (artifact)` "
        "delay row comes from an older untraceable run and must not be cited alongside the "
        "recomputed detectors. Baselines marked **oracle-timed** use the true leak start time "
        "(`t_eval = startTime + horizon`) and are therefore not deployable as written.\n"
    )

    loss = payload["key_results"]["loss"]
    legacy = payload["key_results"]["loss_legacy"]
    repro = payload["key_results"]["loss_flow_only_reproduction"]
    seasonal_exp = payload["key_results"]["loss_seasonal_experiment"]
    placebo = payload["key_results"]["loss_placebo"]
    lines.append("### Loss estimator (reproducible night-flow model, flow-only headline)\n")
    lines.append(f"- Model: **{loss['model']}** — {loss['features']}")
    lines.append(
        f"- Selection: {loss['protocol']} "
        f"(H2 MAE **{loss['h2_mae_m3_h']:.2f} m³/h**; "
        f"expanding-CV MAE with ≥6-month history **{loss['cv_min6m_mae_m3_h']:.2f} m³/h**). "
        "Calendar features are excluded from selection under a disclosed post-hoc "
        "protocol amendment."
    )
    lines.append(f"- Actual 2019 leakage: **{loss['annual_actual_m3']:,.0f} m³/year**")
    lines.append(f"- Predicted 2019 leakage: **{loss['annual_pred_m3']:,.0f} m³/year**")
    lines.append(f"- Annual error: **{loss['annual_error_pct']:.2f}%**")
    lines.append(
        f"- Daily bias (pred − actual): **{loss['bias_m3_h']:.2f} m³/h**, "
        f"95% CI {loss['bias_ci95_m3_h'][0]:.2f} to {loss['bias_ci95_m3_h'][1]:.2f} "
        "(negative = under-predicts leakage)"
    )
    lines.append(
        f"- Daily MAE: **{loss['mae_m3_h']:.2f} m³/h**, "
        f"95% CI {loss['mae_ci95_m3_h'][0]:.2f} to {loss['mae_ci95_m3_h'][1]:.2f}"
    )
    lines.append(
        f"- Loss ratio vs inflow: actual **{loss['actual_loss_ratio_pct']:.2f}%**, "
        f"predicted **{loss['pred_loss_ratio_pct']:.2f}%**"
    )
    lines.append(
        f"- Inflow denominator: **{loss['annual_inflow_m3']:,.0f} m³/year**, "
        f"defined as {loss['inflow_definition']}\n"
    )
    lines.append(
        "> **Correction (unit bug):** an earlier audit version divided leakage by the "
        "82-column `2019_SCADA_Demands.csv`, which is smart-meter demand, not network "
        "inflow. That produced a physically impossible ~0.42% loss ratio. The ratio is now "
        "recomputed against reservoir/transmission inflow `p227 + p235`, giving the "
        "~25-30% range above; the SCADA demands file is no longer used as a denominator.\n"
    )
    lines.append(
        "> **Seasonal terms were tried and rejected.** `flow+season` scores a lower annual "
        f"error ({seasonal_exp['annual_error_pct']:.2f}%) than flow-only "
        f"({loss['annual_error_pct']:.2f}%), but non-seasonal 500-day and 730-day cycles "
        "match or beat it. BattLeDIM leakage accumulates monotonically inside each year, so "
        "day-of-year is a leak-age proxy, not seasonality. The seasonal model is kept only "
        "as a documented failed experiment.\n"
    )
    lines.append("Calendar placebo (all trained on 2018, evaluated on 2019):\n")
    lines.append("| Model | H2 MAE (m³/h) | 2019 MAE (m³/h) | Annual error |")
    lines.append("|---|---|---|---|")
    for p in placebo:
        lines.append(
            f"| {p['model']} | {p['h2_mae_m3_h']:.2f} | {p['mae_2019_m3_h']:.2f} | "
            f"{p['annual_error_pct']:.2f}% |"
        )
    lines.append("")
    da = payload["key_results"].get("demand_audit")
    if da:
        lines.append("### Demand data audit — why `SCADA_Demands` is not in the headline\n")
        lines.append(
            f"- **Unit calibration:** `sum(SCADA_Demands) * "
            f"{da['unit_scale_m3_h_per_file_unit']}` gives "
            f"**{da['scaled_demand_mean_m3_h_2019']:.1f} m³/h** on average in 2019, "
            f"matching inflow − leakage (**{da['inflow_minus_leak_mean_m3_h_2019']:.1f} m³/h**) "
            f"to a ratio of **{da['scaled_to_balance_ratio_2019']:.5f}**."
        )
        lines.append(
            f"- **Fixed profile:** the 2018 and 2019 demand series correlate at "
            f"**{da['year_correlation_5min']:.7f}** (5-minute). A real year-specific "
            "AMR signal would not be this close, so the file behaves like a synthetic "
            "demand pattern."
        )
        lines.append(
            f"- **No leakage signal:** daily demand vs daily leakage correlation is "
            f"**{da['demand_leak_corr_2019']:+.4f}** in 2019."
        )
        lines.append(
            f"- **Feature test:** adding demand to the flow model changes 2018 H2 MAE by "
            f"**{da['feature_test']['delta_h2_mae_m3_h']:+.4f} m³/h** and 2019 MAE by "
            f"**{da['feature_test']['delta_mae_2019_m3_h']:+.4f} m³/h** — no gain. "
            f"A demand-only model has a **{da['feature_test']['demand_only_annual_error_pct']:.2f}%** "
            "annual error."
        )
        lines.append("")
        lines.append("| Estimator | Annual pred | Annual actual | Annual error | Daily MAE | Bias |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        f19 = da["full_day_balance_2019"]
        f18 = da["full_day_balance_2018"]
        n19 = da["night_balance_2019"]
        n18 = da["night_balance_2018"]
        lines.append(
            f"| Full-day balance 2019 (**conditional/oracle**) | "
            f"{f19['annual_pred_m3']:,.0f} | {f19['annual_actual_m3']:,.0f} | "
            f"{f19['annual_error_pct']:.2f}% | {f19['mae_m3_h']:.2f} | "
            f"{f19['bias_m3_h']:+.2f} |"
        )
        lines.append(
            f"| Full-day balance 2018 (**conditional/oracle**) | — | — | "
            f"{f18['annual_error_pct']:.2f}% | {f18['mae_m3_h']:.2f} | — |"
        )
        lines.append(
            f"| Night balance 2019 (**biased by tank refill**) | — | — | "
            f"{n19['annual_error_pct']:.2f}% | — | {n19['bias_m3_h']:+.2f} |"
        )
        lines.append(
            f"| Night balance 2018 (**biased by tank refill**) | — | — | "
            f"{n18['annual_error_pct']:.2f}% | — | {n18['bias_m3_h']:+.2f} |"
        )
        lines.append("")
        lines.append(
            "> **Why the 0.18% full-day number is not the headline:** it is an accounting "
            "identity, `inflow − demand = leakage + storage change`, evaluated with "
            "simulator demand truth. It is an upper bound on what perfect demand metering "
            "would recover, not independent evidence that the loss model is wrong. The "
            "night version is worse because the tank refills at night: +"
            f"{n19['bias_m3_h']:.2f} m³/h in 2019 and +{n18['bias_m3_h']:.2f} m³/h in "
            "2018. 2019 has no level file, so the storage term cannot be applied to the "
            "headline year. The deployable flow-only model (MAE "
            f"{payload['key_results']['loss']['mae_m3_h']:.2f} m³/h) remains the headline.\n"
        )
    lines.append("Comparison with the legacy artifact and the original method:\n")
    lines.append("| Estimator | Annual pred (m³) | Annual error | Bias (m³/h) | MAE (m³/h) |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| Legacy saved artifact (superseded) | {legacy['annual_pred_m3']:,.0f} | "
        f"{legacy['annual_error_pct']:.2f}% | {legacy['bias_m3_h']:.2f} | {legacy['mae_m3_h']:.2f} |"
    )
    lines.append(
        f"| Flow-only reproduction (HEADLINE) | {repro['annual_pred_m3']:,.0f} | "
        f"{repro['annual_error_pct']:.2f}% | {repro['bias_m3_h']:.2f} | {repro['mae_m3_h']:.2f} |"
    )
    lines.append(
        f"| Seasonal experiment (rejected) | {seasonal_exp['annual_pred_m3']:,.0f} | "
        f"{seasonal_exp['annual_error_pct']:.2f}% | — | {seasonal_exp['mae_m3_h']:.2f} |"
    )
    lines.append("")
    lines.append(
        "> The legacy CSV has **no writer in the repository** and its annual prediction "
        f"({legacy['annual_pred_m3']:,.0f} m³) does not match the documented flow-only method "
        f"({repro['annual_pred_m3']:,.0f} m³). It is kept only for traceability. "
        "The old dashboard's 17.11 m³/h and 18.92% are reproducible as estimator errors of "
        "the flow-only method (17.13 / 18.95%), not as the saved artifact's metrics.\n"
    )
    lines.append(
        "Selection caveat: the H2 validation window contains only the leaks that start in "
        "2018 H2. The expanding-window CV column is therefore reported alongside it; the "
        "seasonal candidate is unstable when trained on only 3 months of history, which is a "
        "second reason it is not the headline.\n"
    )
    lines.append("Bias sensitivity diagnostic (±20% of observed bias; uses 2019 labels):\n")
    lines.append("| Scenario | Assumed bias (m³/h) | Corrected annual loss (m³) | Ratio |")
    lines.append("|---|---|---|---|")
    for r in sensitivity_rows:
        lines.append(
            f"| {r['scenario']} | {r['assumed_hourly_bias_m3_h']:.2f} | "
            f"{r['corrected_annual_loss_m3']:,.0f} | {r['corrected_loss_ratio_pct']:.3f}% |"
        )
    lines.append("")

    lines.append("## Dashboard claims that are NOT supported by saved artifacts\n")
    for c in payload["unsupported_dashboard_claims"]:
        lines.append(f"- {c}")
    lines.append("")

    lines.append("## How to reproduce\n")
    lines.append("```powershell")
    lines.append("py -3.12 src/results_audit.py")
    lines.append("```")
    lines.append("")
    lines.append("All per-metric rows (model, protocol, metric, value, CI, n, source, traceable) are in `outputs/audit/metrics.csv`.\n")

    with open(os.path.join(AUDIT_DIR, "RESULTS_AUDIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
