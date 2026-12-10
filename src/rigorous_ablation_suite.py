"""
AquaGuard AI — Rigorous Scientific Ablation & Baseline Suite
Answers the 4 critical defense/review questions honestly:
  1. Localization vs Network-Center & Random-Pipe Baselines (All 19, Abrupt 9, Incipient 10)
  2. Permutation p-values (500 trials) for 6h, 24h, and 7d Detection on 2019
  3. Graph Ablation: Does A_norm actually beat A = I (no-graph) under identical seed & data?
  4. Simple Tabular Baseline (HistGradientBoosting on window stats) vs ST-GCN
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms
from train_onset_detector import (
    AugmentedLeakDataset,
    SpatioTemporalLeakNet,
    build_network_info,
    compute_features,
    predict_series as predict_onset,
    extract_alarms,
)
from train_multiscale_localizer import MultiScaleSTGCN, predict_series as predict_ms
from unified_pipeline import compute_z_slow, extract_meta_alarms
from train_generalizable_stgcn import (
    GeneralizableSTGCN,
    extract_graph_and_physics,
    z_normalize_features,
    predict_series as predict_gen,
)
import wntr

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
AUG_DIR = os.path.join(BASE_DIR, "augmentation", "outputs", "realistic_v2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def permutation_test(alarms, leaks_df, match_days, index_range, n_trials=500):
    obs = evaluate_alarms(alarms, leaks_df, match_days=match_days, n_random_trials=0, index_range=index_range)
    rng = np.random.default_rng(SEED)
    ts_pool = index_range.to_numpy()
    ge_count = 0
    rand_f1s = []
    for _ in range(n_trials):
        r_al = sorted(pd.to_datetime(rng.choice(ts_pool, size=len(alarms), replace=False))) if alarms else []
        ev_r = evaluate_alarms(r_al, leaks_df, match_days=match_days, n_random_trials=0)
        rand_f1s.append(ev_r["f1"])
        if ev_r["f1"] >= obs["f1"]:
            ge_count += 1
    p_val = (ge_count + 1) / (n_trials + 1)
    return obs, float(np.mean(rand_f1s)), float(np.percentile(rand_f1s, 95)), p_val


def test_localization_baselines(leaks_19, pipe_coords, xy19_m, p19_index):
    all_xy = np.array(list(pipe_coords.values()), dtype=np.float32)
    net_center = all_xy.mean(axis=0)
    rng = np.random.default_rng(SEED)

    for subset_name, sub_df in [
        ("ALL 19 LEAKS", leaks_19),
        ("ABRUPT (9)", leaks_19[leaks_19["leakType"] == "abrupt"]),
        ("INCIPIENT (10)", leaks_19[leaks_19["leakType"] != "abrupt"]),
    ]:
        e_model, e_center, e_rand = [], [], []
        for _, row in sub_df.iterrows():
            true_xy = pipe_coords[row["linkID"]]
            t_eval = min(row["startTime"] + pd.Timedelta(hours=6), row["endTime"])
            ti = p19_index.get_indexer([t_eval], method="nearest")[0]
            e_model.append(float(np.linalg.norm(xy19_m[ti] - true_xy)))
            e_center.append(float(np.linalg.norm(net_center - true_xy)))
            rand_picks = all_xy[rng.choice(len(all_xy), size=200, replace=True)]
            e_rand.append(float(np.median(np.linalg.norm(rand_picks - true_xy, axis=1))))
        print(
            f"  {subset_name:>14} | ST-GCN Med={np.median(e_model):6.1f}m (Mean={np.mean(e_model):6.1f}m) | "
            f"Center Med={np.median(e_center):6.1f}m (Mean={np.mean(e_center):6.1f}m) | Rand Med={np.median(e_rand):6.1f}m"
        )


def train_and_eval_ablation(name, A_mat, sensor_coords_norm, train_loader, pos_w, feat18, feat19, p18, p19, leaks_18_h2, leaks_19, pipe_coords, c_min, c_scale):
    torch.manual_seed(SEED)
    model = SpatioTemporalLeakNet(A_mat, sensor_coords_norm).to(DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=DEVICE))
    loc_fn = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    for _ in range(10):
        model.train()
        for xb, fb, yb_det, yb_xy, _ in train_loader:
            xb, yb_det, yb_xy = xb.to(DEVICE), yb_det.to(DEVICE), yb_xy.to(DEVICE)
            opt.zero_grad()
            dl, xy, _, _ = model(xb, fb.to(DEVICE))
            m = yb_det > 0.5
            loss = bce(dl, yb_det) + 2.0 * (loc_fn(xy, yb_xy).mean(dim=-1) * m).sum() / (m.sum() + 1e-6)
            loss.backward()
            opt.step()

    f_zero18 = np.zeros((len(feat18), 6), dtype=np.float32)
    f_zero19 = np.zeros((len(feat19), 6), dtype=np.float32)
    p18_prob, _, _ = predict_onset(model, feat18, f_zero18)
    p19_prob, xy19_norm, _ = predict_onset(model, feat19, f_zero19)

    ps18 = pd.Series(p18_prob, index=p18.index)
    best_thr, best_f1 = 0.85, -1.0
    for thr in [0.75, 0.85, 0.90, 0.95]:
        al = extract_alarms(ps18.loc["2018-07-01":], thr, min_consec=12, cooldown_days=5)
        ev = evaluate_alarms(al, leaks_18_h2, match_days=7.0, n_random_trials=20, index_range=p18.loc["2018-07-01":].index)
        if ev["f1"] > best_f1:
            best_f1, best_thr = ev["f1"], thr

    al_19 = extract_alarms(pd.Series(p19_prob, index=p19.index), best_thr, min_consec=12, cooldown_days=5)
    ev6 = evaluate_alarms(al_19, leaks_19, match_days=0.25, n_random_trials=100, index_range=p19.index)
    ev24 = evaluate_alarms(al_19, leaks_19, match_days=1.0, n_random_trials=100, index_range=p19.index)
    ev7 = evaluate_alarms(al_19, leaks_19, match_days=7.0, n_random_trials=100, index_range=p19.index)

    xy19_m = xy19_norm * c_scale + c_min
    errs = []
    for _, row in leaks_19.iterrows():
        t_eval = min(row["startTime"] + pd.Timedelta(hours=6), row["endTime"])
        ti = p19.index.get_indexer([t_eval], method="nearest")[0]
        errs.append(float(np.linalg.norm(xy19_m[ti] - pipe_coords[row["linkID"]])))

    print(
        f"  {name:<18} | thr={best_thr} (Alarms={ev7['n_alarms']:2d}) | "
        f"6h F1={100*ev6['f1']:4.1f}% | 24h F1={100*ev24['f1']:4.1f}% | 7d F1={100*ev7['f1']:4.1f}% (TP={ev7['tp']:2d}) | "
        f"Loc Med={np.median(errs):5.1f}m"
    )


def main():
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    f_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "f_nom_week.pkl"))
    sensor_coords, A_norm, pipe_coords, c_min, c_scale, pipe_zone, _ = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))
    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    static_offset = np.median(pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True), axis=0, keepdims=True).astype(np.float32)
    feat18 = compute_features(p18_raw, p_nom_df.values.astype(np.float32), day_offset_steps=0, static_offset=static_offset)
    feat19 = compute_features(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)

    # --- 1. LOCALIZATION vs NETWORK CENTER BASELINE ---
    m_ms = MultiScaleSTGCN(A_norm, sensor_coords_norm).to(DEVICE)
    m_ms.load_state_dict(torch.load(os.path.join(OUT_DIR, "multiscale_localizer_model.pt"), map_location=DEVICE, weights_only=True))
    _, xy_ms19_norm = predict_ms(m_ms, feat19)
    xy_ms19_m = xy_ms19_norm * c_scale + c_min
    print("=== 1. LOCALIZATION vs NETWORK CENTER BASELINE (2019 @6h) ===")
    test_localization_baselines(leaks_19, pipe_coords, xy_ms19_m, p19.index)

    # --- 2. PERMUTATION P-VALUES (500 TRIALS) ---
    m_on = SpatioTemporalLeakNet(A_norm, sensor_coords_norm).to(DEVICE)
    m_on.load_state_dict(torch.load(os.path.join(OUT_DIR, "onset_detector_model.pt"), map_location=DEVICE, weights_only=True))
    p_on19, _, _ = predict_onset(m_on, feat19, np.zeros((len(feat19), 6), dtype=np.float32))
    p_ms19, _ = predict_ms(m_ms, feat19)
    _, zs19 = compute_z_slow(p18[p_nom_df.columns], p19[p_nom_df.columns], p_nom_df)
    al_meta = extract_meta_alarms(pd.Series(p_on19, index=p19.index), pd.Series(p_ms19, index=p19.index), zs19, 0.7, 0.2, 0.80, consec=18, cooldown_days=5)

    wn_lt = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    A_lt, coords_lt, phys_lt, _, _, _ = extract_graph_and_physics(wn_lt, p_nom_df.columns)
    m_gen = GeneralizableSTGCN(attn_temp=0.25).to(DEVICE)
    m_gen.load_state_dict(torch.load(os.path.join(OUT_DIR, "generalizable_stgcn_model.pt"), map_location=DEVICE, weights_only=True))
    healthy_sd = np.clip(feat18[:2016].std(axis=0, keepdims=True), 0.04, None)
    feat19_z = np.clip(feat19 / healthy_sd, -10.0, 10.0).astype(np.float32)
    p_gen19, _ = predict_gen(m_gen, feat19_z, torch.tensor(A_lt, device=DEVICE), torch.tensor(coords_lt, device=DEVICE), torch.tensor(phys_lt, device=DEVICE))
    al_gen = extract_alarms(pd.Series(p_gen19, index=p19.index), 0.90, min_consec=12, cooldown_days=5)

    print("\n=== 2. PERMUTATION P-VALUES (500 RANDOM TRIALS ON 2019) ===")
    for lbl, al in [("Unified Meta-Fusion", al_meta), ("Generalizable ST-GCN", al_gen)]:
        print(f"  [{lbl}] (n_alarms={len(al)})")
        for wl, md in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
            obs, r_mean, r_p95, pval = permutation_test(al, leaks_19, md, p19.index, n_trials=500)
            print(f"    Win={wl:>3} | Obs F1={100*obs['f1']:5.1f}% | RandMean={100*r_mean:5.1f}% | RandP95={100*r_p95:5.1f}% | p={pval:.4f}")

    # --- 3. GRAPH ABLATION (A_norm vs A = I) & SIMPLE GBM BASELINE ---
    print("\n=== 3. GRAPH ABLATION (A_norm vs A=I vs HistGBM) — 100 realistic_v2 train sc., 10 epochs ===")
    manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))
    sub_manifest = manifest_df[manifest_df["split"] == "train"].iloc[:100]
    train_ds = AugmentedLeakDataset("train", sub_manifest, p_nom_df, f_nom_df, pipe_coords, pipe_zone, c_min, c_scale, sample_step=12, add_noise=True)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    pos_w = float((1.0 - train_ds.y_det.mean()) / max(train_ds.y_det.mean(), 1e-4))

    A_eye = np.eye(len(p_nom_df.columns), dtype=np.float32)
    train_and_eval_ablation("ST-GCN (A_norm)", A_norm, sensor_coords_norm, train_loader, pos_w, feat18, feat19, p18, p19, leaks_18_h2, leaks_19, pipe_coords, c_min, c_scale)
    train_and_eval_ablation("No-Graph (A = I)", A_eye, sensor_coords_norm, train_loader, pos_w, feat18, feat19, p18, p19, leaks_18_h2, leaks_19, pipe_coords, c_min, c_scale)

    # Simple Tabular Baseline: HistGBM on window mean/min/last of diff24 & diff7d
    def window_stats_from_feat(f):
        # f: (T, 33, 2) -> rolling 6h stats across sensors
        df0 = pd.DataFrame(f[:, :, 0])
        df1 = pd.DataFrame(f[:, :, 1])
        m0 = df0.rolling(72, min_periods=1).mean().values
        m1 = df1.rolling(72, min_periods=1).mean().values
        return np.concatenate([f[:, :, 0], f[:, :, 1], m0, m1], axis=1).astype(np.float32)

    X_gbm = np.concatenate([train_ds.X[:, -1, :, 0], train_ds.X[:, -1, :, 1], train_ds.X[:, :, :, 0].mean(axis=1), train_ds.X[:, :, :, 1].mean(axis=1)], axis=1)
    gbm = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=SEED)
    gbm.fit(X_gbm, train_ds.y_det)
    p18_g = gbm.predict_proba(window_stats_from_feat(feat18))[:, 1]
    p19_g = gbm.predict_proba(window_stats_from_feat(feat19))[:, 1]
    best_thr_g, best_f1_g = 0.5, -1.0
    for thr in [0.3, 0.5, 0.7, 0.85]:
        al = extract_alarms(pd.Series(p18_g, index=p18.index).loc["2018-07-01":], thr, min_consec=12, cooldown_days=5)
        ev = evaluate_alarms(al, leaks_18_h2, match_days=7.0, n_random_trials=20, index_range=p18.loc["2018-07-01":].index)
        if ev["f1"] > best_f1_g:
            best_f1_g, best_thr_g = ev["f1"], thr
    al_19_g = extract_alarms(pd.Series(p19_g, index=p19.index), best_thr_g, min_consec=12, cooldown_days=5)
    ev6_g = evaluate_alarms(al_19_g, leaks_19, match_days=0.25, n_random_trials=100, index_range=p19.index)
    ev24_g = evaluate_alarms(al_19_g, leaks_19, match_days=1.0, n_random_trials=100, index_range=p19.index)
    ev7_g = evaluate_alarms(al_19_g, leaks_19, match_days=7.0, n_random_trials=100, index_range=p19.index)
    print(f"  {'HistGBM (No-Graph)':<18} | thr={best_thr_g} (Alarms={ev7_g['n_alarms']:2d}) | 6h F1={100*ev6_g['f1']:4.1f}% | 24h F1={100*ev24_g['f1']:4.1f}% | 7d F1={100*ev7_g['f1']:4.1f}% (TP={ev7_g['tp']:2d}) | Loc Med=N/A")


if __name__ == "__main__":
    main()
