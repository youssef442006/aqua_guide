"""
AquaGuard AI — Causal Multi-Scale HistGBM Onset Detector + Hybrid Fusion
Zero-Leakage Protocol:
  - Train:       realistic_v2 'train' (206 scenarios) + Domain Randomization
  - Val:         realistic_v2 'val'   (43 unseen-pipe scenarios)
  - Held-Out:    realistic_v2 'test'  (44 unseen-pipe scenarios)
  - Calibrate:   2018 H2 real SCADA (threshold & fusion weights ONLY;
                 2018-supervised, not strict zero-oracle)
  - Hold-Out:    2019 real SCADA (single-shot status unverified)
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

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
    AUG_DIR,
)
from eval_v2_fusion import predict_v2_fast
from unified_pipeline import compute_z_slow

SEED = 42
np.random.seed(SEED)


def extract_tabular_features(feat_5ch):
    """
    Convert (T, S, 5) strictly causal sensor features into (T, F) network summary features.
    Channels: [diff6h, diff24h, diff72h, diff7d, spatial_grad]
    """
    T, S, C = feat_5ch.shape
    cols = []
    for c in range(C):
        x = feat_5ch[:, :, c]
        xs = np.sort(x, axis=1)
        cols.append(xs[:, 0])                    # min (strongest drop)
        cols.append(xs[:, max(0, S // 10)])      # p10
        cols.append(xs[:, :3].mean(axis=1))      # top-3 drop mean
        cols.append(np.median(x, axis=1))        # median
        cols.append(x.mean(axis=1))              # mean
        cols.append(xs[:, -3:].mean(axis=1))     # top-3 rise mean
        cols.append(x.std(axis=1))               # spatial spread

    # Causal temporal slopes & volatility on ch0 (diff6h) and ch1 (diff24h)
    drop6 = np.sort(feat_5ch[:, :, 0], axis=1)[:, :3].mean(axis=1)
    drop24 = np.sort(feat_5ch[:, :, 1], axis=1)[:, :3].mean(axis=1)
    slope_6_1h = np.zeros(T, dtype=np.float32)
    slope_6_1h[12:] = drop6[12:] - drop6[:-12]
    slope_24_3h = np.zeros(T, dtype=np.float32)
    slope_24_3h[36:] = drop24[36:] - drop24[:-36]
    vol_6h = pd.Series(drop6).rolling(72, min_periods=1).std().fillna(0.0).values.astype(np.float32)
    cols.extend([slope_6_1h, slope_24_3h, vol_6h])

    return np.stack(cols, axis=1).astype(np.float32)


def add_scada_domain_noise(feat, rng):
    """Apply realistic SCADA drift, scaling, white noise, and 10% dropout."""
    f = feat.copy()
    T, S, C = f.shape
    f *= rng.uniform(0.85, 1.15, size=(1, S, 1)).astype(np.float32)
    f += rng.normal(0.0, 0.05, size=(1, S, 1)).astype(np.float32)
    f += rng.normal(0.0, 0.04, size=(1, 1, 1)).astype(np.float32)
    f += rng.normal(0.0, 0.035, size=f.shape).astype(np.float32)
    drop_idx = rng.choice(S, size=max(1, S // 10), replace=False)
    f[:, drop_idx, :] = 0.0
    return f


def load_split_tabular(split, manifest_df, p_nom_df, A_norm, sample_step=12, n_aug=1):
    rng = np.random.default_rng(SEED)
    p_cols = [f"P_{c}" for c in p_nom_df.columns]
    p_nom_arr = p_nom_df.values.astype(np.float32)
    sub = manifest_df[manifest_df["split"] == split]

    X_list, y_list = [], []
    for _, row in sub.iterrows():
        sid = row["scenario_id"]
        df = pd.read_parquet(os.path.join(AUG_DIR, "timeseries", f"{sid}.parquet"))
        P_arr = df[p_cols].values.astype(np.float32)
        day_off = pd.Timestamp(df["timestamp"].iloc[0]).weekday() * 288
        feat = compute_features_v2(P_arr, p_nom_arr, A_norm, day_offset_steps=day_off)

        y_det = np.zeros(len(df), dtype=np.int32)
        lbl_path = os.path.join(AUG_DIR, "leak_labels", f"{sid}.parquet")
        if os.path.exists(lbl_path):
            ldf = pd.read_parquet(lbl_path)
            col_det = "leak_detectable" if "leak_detectable" in ldf.columns else "leak_active"
            ldf_act = ldf[(ldf[col_det] == 1) & (ldf["leak_rate_m3h"] >= 1.5)].copy()
            if len(ldf_act) > 0:
                ldf_act["ts_dt"] = pd.to_datetime(ldf_act["timestamp"])
                ldf_act["onset_dt"] = pd.to_datetime(ldf_act["leak_onset_time"])
                age_h = (ldf_act["ts_dt"] - ldf_act["onset_dt"]).dt.total_seconds() / 3600.0
                ldf_onset = ldf_act[(age_h >= 0) & (age_h <= 96.0)]
                ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
                for ts in ldf_onset["timestamp"].unique():
                    ti = ts_to_idx.get(ts)
                    if ti is not None:
                        y_det[ti] = 1

        sel = np.arange(288, len(df), sample_step)
        X_list.append(extract_tabular_features(feat)[sel])
        y_list.append(y_det[sel])
        for _ in range(n_aug):
            f_noisy = add_scada_domain_noise(feat, rng)
            X_list.append(extract_tabular_features(f_noisy)[sel])
            y_list.append(y_det[sel])

    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def main():
    print("Training Causal Multi-Scale HistGBM Onset Detector...")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sensor_coords, A_norm, _, c_min, c_scale = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)
    manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))

    X_tr, y_tr = load_split_tabular("train", manifest_df, p_nom_df, A_norm, sample_step=12, n_aug=1)
    X_va, y_va = load_split_tabular("val", manifest_df, p_nom_df, A_norm, sample_step=12, n_aug=0)
    X_te, y_te = load_split_tabular("test", manifest_df, p_nom_df, A_norm, sample_step=12, n_aug=0)
    print(f"Tabular samples -> train: {len(X_tr)} (pos={y_tr.sum()}), val: {len(X_va)}, test: {len(X_te)}")

    clf = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=SEED,
    )
    clf.fit(X_tr, y_tr)
    with open(os.path.join(OUT_DIR, "causal_histgbm_model.pkl"), "wb") as f:
        pickle.dump(clf, f)

    va_auc = roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1])
    te_auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
    print(f"[Held-Out Synthetic] Val AUC={va_auc:.4f} | Test (44 unseen-pipe scenarios) AUC={te_auc:.4f}")

    # Real SCADA 2018 H2 Calibration + 2019 Single-Shot Evaluation
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat18 = compute_features_v2(p18_raw, p_nom_df.values.astype(np.float32), A_norm, day_offset_steps=0, static_offset=static_offset)
    feat19 = compute_features_v2(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), A_norm, day_offset_steps=288, static_offset=static_offset)

    p_gb18 = clf.predict_proba(extract_tabular_features(feat18))[:, 1]
    p_gb19 = clf.predict_proba(extract_tabular_features(feat19))[:, 1]

    m_v2 = MultiScaleSTGCN_V2(A_norm, sensor_coords_norm, in_channels=5).to(DEVICE)
    m_v2.load_state_dict(torch.load(os.path.join(OUT_DIR, "v2_stgcn_model.pt"), map_location=DEVICE, weights_only=True))
    p_v2_18, _ = predict_v2_fast(m_v2, feat18)
    p_v2_19, _ = predict_v2_fast(m_v2, feat19)

    zs18, zs19 = compute_z_slow(p18[p_nom_df.columns], p19[p_nom_df.columns], p_nom_df)
    zp18 = 1.0 / (1.0 + np.exp(-(zs18.values - 6.5) / 1.5))
    zp19 = 1.0 / (1.0 + np.exp(-(zs19.values - 6.5) / 1.5))

    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    mask_h2 = p18.index >= "2018-07-01"
    idx_h2 = p18.index[mask_h2]
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()

    # 1. Standalone HistGBM calibrated on 2018 H2
    best_gb, best_f1_gb = None, -1.0
    s18_gb = pd.Series(p_gb18[mask_h2], index=idx_h2)
    for thr in [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]:
        for consec in [6, 12, 18]:
            r = evaluate_alarms(extract_alarms(s18_gb, thr, consec=consec), leaks_18_h2, match_days=7, n_random_trials=1, index_range=idx_h2)
            if r["f1"] > best_f1_gb:
                best_f1_gb, best_gb = r["f1"], (thr, consec)
    print(f"\n[HistGBM Standalone 2018 H2 Calib] thr={best_gb[0]}, consec={best_gb[1]} -> H2 F1={best_f1_gb*100:.1f}%")
    al_gb19 = extract_alarms(pd.Series(p_gb19, index=p19.index), best_gb[0], consec=best_gb[1])
    print("=== 2019 RESULTS (Causal HistGBM Standalone) ===")
    for md, label in [(0.25, "6h"), (1, "24h"), (7, "7d")]:
        r = evaluate_alarms(al_gb19, leaks_19, match_days=md, n_random_trials=200, index_range=p19.index)
        print(f"  {label:>3s} | F1={r['f1']*100:5.1f}% | Rec={r['recall']*100:5.1f}% | Prec={r['precision']*100:5.1f}% | TP={r['tp']}/19 | FP={r['fp']} | RandF1={r['rand_f1']*100:4.1f}%")

    # 2. Hybrid (HistGBM + V2_STGCN + Z_slow) calibrated on 2018 H2
    best_hyb, best_f1_hyb = None, -1.0
    for w_gb, w_v2 in [(0.5, 0.3), (0.4, 0.4), (0.3, 0.5), (0.4, 0.3), (0.6, 0.2)]:
        w_zs = round(1.0 - w_gb - w_v2, 2)
        s18 = pd.Series((w_gb * p_gb18 + w_v2 * p_v2_18 + w_zs * zp18)[mask_h2], index=idx_h2)
        for thr in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70]:
            for consec in [6, 12, 18]:
                r = evaluate_alarms(extract_alarms(s18, thr, consec=consec), leaks_18_h2, match_days=7, n_random_trials=1, index_range=idx_h2)
                if r["f1"] > best_f1_hyb:
                    best_f1_hyb, best_hyb = r["f1"], (w_gb, w_v2, w_zs, thr, consec)
    w_gb, w_v2, w_zs, thr, consec = best_hyb
    print(f"\n[Hybrid 2018 H2 Calib] w_gb={w_gb}, w_v2={w_v2}, w_zs={w_zs}, thr={thr}, consec={consec} -> H2 F1={best_f1_hyb*100:.1f}%")
    al_hyb19 = extract_alarms(pd.Series(w_gb * p_gb19 + w_v2 * p_v2_19 + w_zs * zp19, index=p19.index), thr, consec=consec)
    print("=== 2019 RESULTS (Hybrid: HistGBM + V2_STGCN + Z_slow) ===")
    for md, label in [(0.25, "6h"), (1, "24h"), (7, "7d")]:
        r = evaluate_alarms(al_hyb19, leaks_19, match_days=md, n_random_trials=200, index_range=p19.index)
        print(f"  {label:>3s} | F1={r['f1']*100:5.1f}% | Rec={r['recall']*100:5.1f}% | Prec={r['precision']*100:5.1f}% | TP={r['tp']}/19 | FP={r['fp']} | RandF1={r['rand_f1']*100:4.1f}%")


if __name__ == "__main__":
    main()
