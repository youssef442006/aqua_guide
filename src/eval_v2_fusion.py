"""
AquaGuard AI — Fast V2 Fusion (MultiScaleSTGCN_V2 + Z_slow + MultiScaleSTGCN Localizer)
Thresholds calibrated on 2018 H2 (2018-supervised). 2019 is a hold-out test;
its single-shot status is unverified because no timestamped freeze log exists.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms
from train_v2_stgcn import (
    MultiScaleSTGCN_V2,
    build_network_info,
    compute_features_v2,
    extract_alarms,
    DEVICE,
    DATA_DIR,
    OUT_DIR,
)
from unified_pipeline import compute_z_slow
from train_multiscale_localizer import MultiScaleSTGCN, predict_series as predict_ms
from train_onset_detector import compute_features as compute_features_v1

def predict_v2_fast(model, feat, batch_size=512):
    """Precompute cumsum once so full-year inference takes ~5s instead of 4m."""
    T, S, C = feat.shape
    pad_f = np.repeat(feat[:1], 71, axis=0)
    ff = np.concatenate([pad_f, feat], axis=0)
    pad_s = np.repeat(feat[:1], 863, axis=0)
    fs = np.concatenate([pad_s, feat], axis=0)
    cs = np.concatenate([np.zeros((1, S, C), dtype=np.float32), np.cumsum(fs, axis=0)], axis=0)

    probs, xys = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, T, batch_size):
            idx = np.arange(i, min(i + batch_size, T))
            fast_bins = [
                np.stack([ff[idx + k * 6 + j] for j in range(6)], axis=0).mean(axis=0)
                for k in range(12)
            ]
            xf = np.stack(fast_bins, axis=1).astype(np.float32)
            slow_bins = [
                (cs[idx + k * 72 + 72] - cs[idx + k * 72]) / 72.0
                for k in range(12)
            ]
            xs = np.stack(slow_bins, axis=1).astype(np.float32)
            dl, xy, _ = model(torch.from_numpy(xf).to(DEVICE), torch.from_numpy(xs).to(DEVICE))
            probs.append(torch.sigmoid(dl).cpu().numpy())
            xys.append(xy.cpu().numpy())
    return np.concatenate(probs), np.concatenate(xys)


def main():
    print(f"Running Fast V2 Fusion on {DEVICE}...")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sensor_coords, A_norm, pipe_coords, c_min, c_scale = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    m_v2 = MultiScaleSTGCN_V2(A_norm, sensor_coords_norm, in_channels=5).to(DEVICE)
    m_v2.load_state_dict(torch.load(os.path.join(OUT_DIR, "v2_stgcn_model.pt"), map_location=DEVICE, weights_only=True))

    m_ms = MultiScaleSTGCN(A_norm, sensor_coords_norm).to(DEVICE)
    m_ms.load_state_dict(torch.load(os.path.join(OUT_DIR, "multiscale_localizer_model.pt"), map_location=DEVICE, weights_only=True))

    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat18_v2 = compute_features_v2(p18_raw, p_nom_df.values.astype(np.float32), A_norm, day_offset_steps=0, static_offset=static_offset)
    feat19_v2 = compute_features_v2(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), A_norm, day_offset_steps=288, static_offset=static_offset)

    p_v2_18, _ = predict_v2_fast(m_v2, feat18_v2)
    p_v2_19, xy_v2_19 = predict_v2_fast(m_v2, feat19_v2)

    feat18_v1 = compute_features_v1(p18_raw, p_nom_df.values.astype(np.float32), day_offset_steps=0, static_offset=static_offset)
    feat19_v1 = compute_features_v1(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)
    p_ms18, _ = predict_ms(m_ms, feat18_v1)
    p_ms19, xy_ms19 = predict_ms(m_ms, feat19_v1)

    zs18, zs19 = compute_z_slow(p18[p_nom_df.columns], p19[p_nom_df.columns], p_nom_df)
    zp18 = 1.0 / (1.0 + np.exp(-(zs18.values - 6.5) / 1.5))
    zp19 = 1.0 / (1.0 + np.exp(-(zs19.values - 6.5) / 1.5))

    # Calibrate strictly on 2018 H2
    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    mask_h2 = p18.index >= "2018-07-01"
    idx_h2 = p18.index[mask_h2]

    best_cfg, best_f1 = None, -1.0
    for w_v2, w_ms in [(0.7, 0.1), (0.6, 0.2), (0.5, 0.3), (0.8, 0.0), (0.6, 0.1)]:
        w_zs = round(1.0 - w_v2 - w_ms, 2)
        s18 = pd.Series((w_v2 * p_v2_18 + w_ms * p_ms18 + w_zs * zp18)[mask_h2], index=idx_h2)
        for thr in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            for consec in [6, 12, 18]:
                al = extract_alarms(s18, thr, consec=consec)
                r = evaluate_alarms(al, leaks_18_h2, match_days=7, n_random_trials=1, index_range=idx_h2)
                if r["f1"] > best_f1:
                    best_f1 = r["f1"]
                    best_cfg = (w_v2, w_ms, w_zs, thr, consec)

    w_v2, w_ms, w_zs, thr, consec = best_cfg
    print(f"[2018 H2 Calibration] w_v2={w_v2}, w_ms={w_ms}, w_zs={w_zs}, thr={thr}, consec={consec} -> 2018 H2 F1={best_f1*100:.1f}%")

    s19 = pd.Series(w_v2 * p_v2_19 + w_ms * p_ms19 + w_zs * zp19, index=p19.index)
    alarms_19 = extract_alarms(s19, thr, consec=consec)
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()

    print("\n=== 2019 RESULTS (V2 + MultiScale + Z_slow Fusion) ===")
    for md, label in [(0.25, "6h"), (1, "24h"), (7, "7d")]:
        r = evaluate_alarms(alarms_19, leaks_19, match_days=md, n_random_trials=200, index_range=p19.index)
        print(f"  {label:>3s} | F1={r['f1']*100:5.1f}% | Rec={r['recall']*100:5.1f}% | Prec={r['precision']*100:5.1f}% | TP={r['tp']}/19 | FP={r['fp']} | RandF1={r['rand_f1']*100:4.1f}%")

    # Compare localization: MS_v1 vs V2 vs 50/50 blend
    for name, xy_arr in [("MultiScale_V1", xy_ms19), ("V2_STGCN", xy_v2_19), ("Blend_50_50", 0.5 * xy_ms19 + 0.5 * xy_v2_19)]:
        d6_list, d24_list = [], []
        for _, lrow in leaks_19.iterrows():
            pid = lrow["linkID"]
            if pid not in pipe_coords:
                continue
            true_xy = pipe_coords[pid]
            i6 = p19.index.get_indexer([min(p19.index[-1], lrow["startTime"] + pd.Timedelta(hours=6))], method="nearest")[0]
            i24 = p19.index.get_indexer([min(p19.index[-1], lrow["startTime"] + pd.Timedelta(hours=24))], method="nearest")[0]
            d6_list.append(float(np.linalg.norm((xy_arr[i6] * c_scale + c_min) - true_xy)))
            d24_list.append(float(np.linalg.norm((xy_arr[i24] * c_scale + c_min) - true_xy)))
        print(f"  Loc [{name:13s}] @6h Med={np.median(d6_list):.1f}m (Mean={np.mean(d6_list):.1f}m) | @24h Med={np.median(d24_list):.1f}m")


if __name__ == "__main__":
    main()
