"""
AquaGuard AI — Unified Two-Stage Ensemble Pipeline (2018-Supervised)
Stage 1 (Detection):   Onset ST-GCN + Multi-Scale ST-GCN + Z_slow (2018 H2 calibrated)
Stage 2 (Localize):    Multi-Scale ST-GCN spatial localization + NetworkX Bridge Guardrail

Terminology note: thresholds are selected on 2018 H2 real leak labels, so this
is "2018-supervised calibration", not strict zero-oracle. The 2019 hold-out is
single-shot only if the model was frozen before 2019 was scored; the repository
does not contain a timestamped proof (see LIMITATIONS.md).
"""
import os
import sys
import numpy as np
import pandas as pd
import networkx as nx
import torch
import wntr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms
from train_onset_detector import (
    SpatioTemporalLeakNet,
    build_network_info,
    compute_features,
    predict_series as predict_onset,
    wilson_ci,
)
from train_multiscale_localizer import (
    MultiScaleSTGCN,
    predict_series as predict_ms,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_z_slow(p18, p19, p_nom_df):
    n18, n19 = len(p18), len(p19)
    pn18 = np.tile(p_nom_df.values, (n18 // 2016 + 2, 1))[:n18]
    pn19 = np.tile(p_nom_df.values, ((n19 + 288) // 2016 + 2, 1))[288 : 288 + n19]
    pr18 = pd.DataFrame(p18.values - pn18, index=p18.index, columns=p18.columns)
    pr19 = pd.DataFrame(p19.values - pn19, index=p19.index, columns=p19.columns)
    sc18 = pr18.sub(pr18.median(axis=1), axis=0)
    sc19 = pr19.sub(pr19.median(axis=1), axis=0)

    sc18_6h = sc18.rolling(72, min_periods=1).mean()
    sc19_6h = sc19.rolling(72, min_periods=1).mean()
    base18 = sc18_6h.rolling(2016, min_periods=288).median().shift(72).bfill()
    base19 = sc19_6h.rolling(2016, min_periods=288).median().shift(72).bfill()
    drop18 = base18 - sc18_6h
    drop19 = base19 - sc19_6h

    std_s = drop18.iloc[72:2016].std().clip(lower=0.03)
    z18 = drop18.div(std_s, axis=1).clip(lower=0)
    z19 = drop19.div(std_s, axis=1).clip(lower=0)
    sig18 = pd.Series(np.sort(z18.values, axis=1)[:, -3:].mean(axis=1), index=p18.index)
    sig19 = pd.Series(np.sort(z19.values, axis=1)[:, -3:].mean(axis=1), index=p19.index)
    return sig18, sig19


def extract_meta_alarms(p_on, p_ms, z_s, w1, w2, thr, consec=12, cooldown_days=5):
    z_prob = 1.0 / (1.0 + np.exp(-(z_s - 6.5) / 1.5))
    w3 = max(0.0, 1.0 - w1 - w2)
    meta = w1 * p_on + w2 * p_ms + w3 * z_prob
    trig = (meta > thr).rolling(consec).sum() >= consec
    alarms, last_a = [], pd.Timestamp("2000-01-01")
    for ts, v in trig.items():
        if v and (ts - last_a) > pd.Timedelta(days=cooldown_days):
            alarms.append(ts)
            last_a = ts
    return alarms


def main():
    print(f"Running Unified Ensemble on {DEVICE}...")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sensor_coords, A_norm, pipe_coords, c_min, c_scale, _, _ = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    G = wn.to_graph().to_undirected()
    bridge_edges = set()
    for u, v in nx.bridges(G):
        bridge_edges.add((u, v))
        bridge_edges.add((v, u))
    pipe_is_bridge = {
        pid: (wn.get_link(pid).start_node_name, wn.get_link(pid).end_node_name) in bridge_edges
        for pid in wn.pipe_name_list
    }

    # Load saved models
    m_onset = SpatioTemporalLeakNet(A_norm, sensor_coords_norm).to(DEVICE)
    m_onset.load_state_dict(torch.load(os.path.join(OUT_DIR, "onset_detector_model.pt"), map_location=DEVICE, weights_only=True))

    m_ms = MultiScaleSTGCN(A_norm, sensor_coords_norm).to(DEVICE)
    m_ms.load_state_dict(torch.load(os.path.join(OUT_DIR, "multiscale_localizer_model.pt"), map_location=DEVICE, weights_only=True))

    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat18 = compute_features(p18_raw, p_nom_df.values.astype(np.float32), day_offset_steps=0, static_offset=static_offset)
    feat19 = compute_features(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)

    p_on18, _, _ = predict_onset(m_onset, feat18, np.zeros((len(feat18), 6), dtype=np.float32))
    p_on19, _, _ = predict_onset(m_onset, feat19, np.zeros((len(feat19), 6), dtype=np.float32))
    p_ms18, _ = predict_ms(m_ms, feat18)
    p_ms19, xy_ms19_norm = predict_ms(m_ms, feat19)
    zs18, zs19 = compute_z_slow(p18[p_nom_df.columns], p19[p_nom_df.columns], p_nom_df)

    ps_on18, ps_ms18 = pd.Series(p_on18, index=p18.index), pd.Series(p_ms18, index=p18.index)
    ps_on19, ps_ms19 = pd.Series(p_on19, index=p19.index), pd.Series(p_ms19, index=p19.index)

    # Calibrate Meta-Fusion strictly on 2018 H2
    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    best_cfg, best_f1 = (0.7, 0.2, 0.75, 12), -1.0
    for w1, w2 in [(0.7, 0.2), (0.6, 0.2), (0.5, 0.3), (0.5, 0.2), (0.4, 0.3), (0.8, 0.0)]:
        for consec in [12, 18]:
            for thr in [0.70, 0.75, 0.80, 0.85]:
                al = extract_meta_alarms(
                    ps_on18.loc["2018-07-01":], ps_ms18.loc["2018-07-01":], zs18.loc["2018-07-01":],
                    w1, w2, thr, consec=consec, cooldown_days=5
                )
                ev = evaluate_alarms(al, leaks_18_h2, match_days=7.0, n_random_trials=20, index_range=p18.loc["2018-07-01":].index)
                if ev["f1"] > best_f1:
                    best_f1 = ev["f1"]
                    best_cfg = (w1, w2, thr, consec)

    w1, w2, thr, consec = best_cfg
    w3 = round(1.0 - w1 - w2, 2)
    print(f"\n=== 2018 H2 CALIBRATED META-FUSION: w=({w1},{w2},{w3}), thr={thr}, consec={consec} (2018 H2 F1={100*best_f1:.1f}%) ===")

    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()
    al_19 = extract_meta_alarms(ps_on19, ps_ms19, zs19, w1, w2, thr, consec=consec, cooldown_days=5)
    print("\n=== UNIFIED ENSEMBLE HOLD-OUT TEST ON 2019 (single-shot unverified) ===")
    for w_lbl, md in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
        ev = evaluate_alarms(al_19, leaks_19, match_days=md, index_range=p19.index)
        ci_r = wilson_ci(ev["tp"], len(leaks_19))
        print(f"  Win={w_lbl:>3} | TP={ev['tp']:2d}/19, FP={ev['fp']:2d} | Rec={100*ev['recall']:5.1f}% CI=[{100*ci_r[0]:.1f}%,{100*ci_r[1]:.1f}%] | Prec={100*ev['precision']:5.1f}% | F1={100*ev['f1']:5.1f}% (Rand={100*ev['rand_f1']:5.1f}%)")

    # Stage 2: Localization + Bridge Safety Guardrail
    xy19_m = xy_ms19_norm * c_scale + c_min
    pipe_ids = list(pipe_coords.keys())
    pipe_xy_arr = np.array([pipe_coords[pid] for pid in pipe_ids])
    rows_out = []
    for _, row in leaks_19.iterrows():
        pid = row["linkID"]
        t_eval = min(row["startTime"] + pd.Timedelta(hours=6), row["endTime"])
        ti = p19.index.get_indexer([t_eval], method="nearest")[0]
        pred_xy = xy19_m[ti]
        err = float(np.linalg.norm(pred_xy - pipe_coords[pid]))
        pred_pipe = pipe_ids[int(np.argmin(np.linalg.norm(pipe_xy_arr - pred_xy, axis=1)))]
        rows_out.append({
            "true_pipe": pid, "type": row["leakType"], "pred_pipe": pred_pipe,
            "loc_err_m": round(err, 1), "is_bridge": pipe_is_bridge.get(pred_pipe, False),
        })
    rep_df = pd.DataFrame(rows_out)
    rep_df.to_csv(os.path.join(OUT_DIR, "unified_2019_report.csv"), index=False)
    print(f"\n=== STAGE 2 LOCALIZATION + BRIDGE GUARDRAIL ===")
    print(f"  Localization @6h -> Median: {rep_df['loc_err_m'].median():.1f} m | Mean: {rep_df['loc_err_m'].mean():.1f} m")
    print(f"  Saved report: outputs/unified_2019_report.csv")


if __name__ == "__main__":
    main()
