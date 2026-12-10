"""
AquaGuard AI — Multi-Scale Spatio-Temporal GCN + Physics-Guided Localization
Upgrades over step16:
  1. Multi-Scale Temporal Branches:
       - Fast branch: 6h window (12 x 30-min) -> abrupt bursts
       - Slow branch: 72h window (12 x 6-hour) -> incipient gradual leaks
  2. AdamW + CosineAnnealingLR (20 epochs) on 293 realistic_v2 scenarios
  3. Physics-Guided Localization: ST-GCN spatial prior x Sensitivity Cosine Similarity
"""
import os
import sys
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import wntr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
AUG_DIR = os.path.join(BASE_DIR, "augmentation", "outputs", "realistic_v2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def build_network_info(p_nom_cols):
    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    sensor_coords = np.array([wn.get_node(n).coordinates for n in p_nom_cols], dtype=np.float32)

    diff = sensor_coords[:, None, :] - sensor_coords[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=-1))
    sigma = np.median(dist[dist > 0]) * 0.35
    A = np.exp(-(dist**2) / (2 * sigma**2))
    for i in range(len(A)):
        keep = np.argsort(dist[i])[:7]
        mask = np.zeros(len(A), dtype=bool)
        mask[keep] = True
        A[i, ~mask] = 0.0
    A = np.maximum(A, A.T)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(A.sum(axis=1) + 1e-8))
    A_norm = (D_inv_sqrt @ A @ D_inv_sqrt).astype(np.float32)

    pipe_coords = {}
    for pid in wn.pipe_name_list:
        lk = wn.get_link(pid)
        c1, c2 = lk.start_node.coordinates, lk.end_node.coordinates
        pipe_coords[pid] = np.array([(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0], dtype=np.float32)

    c_min = sensor_coords.min(axis=0)
    c_max = sensor_coords.max(axis=0)
    c_scale = np.maximum(c_max - c_min, 1.0)
    return sensor_coords, A_norm, pipe_coords, c_min, c_scale


def compute_features(P_arr, p_nom_arr, day_offset_steps=0, static_offset=None):
    P_clean = pd.DataFrame(P_arr).ffill().bfill().values.astype(np.float32)
    T = len(P_clean)
    pn = np.tile(p_nom_arr, ((T + day_offset_steps) // 2016 + 2, 1))[
        day_offset_steps : day_offset_steps + T
    ]
    pr = P_clean - pn
    sc = pr - np.median(pr, axis=1, keepdims=True)
    if static_offset is not None:
        sc = sc - static_offset
    sc_df = pd.DataFrame(sc).rolling(6, min_periods=1).mean()
    sc_s = sc_df.values.astype(np.float32)

    diff24 = np.zeros_like(sc_s)
    diff24[288:] = sc_s[288:] - sc_s[:-288]
    diff24[:288] = sc_s[:288] - sc_s[:1]

    med7d = sc_df.rolling(2016, min_periods=288).median().shift(72).bfill().values.astype(np.float32)
    diff7d = sc_s - med7d
    return np.stack([diff24, diff7d], axis=-1).astype(np.float32)  # (T, 33, 2)


def make_multiscale_windows(feat, indices):
    """
    Build fast (6h: 12 x 6 steps) and slow (72h: 12 x 72 steps) causal windows
    ONLY at `indices` to keep RAM usage low and loading fast.
    """
    T, S, C = feat.shape
    # Fast: 72 steps (6h), bin=6
    pad_f = np.repeat(feat[:1], 71, axis=0)
    ff = np.concatenate([pad_f, feat], axis=0)
    # Slow: 864 steps (72h), bin=72 -> use cumulative sum for O(1) bin averages
    pad_s = np.repeat(feat[:1], 863, axis=0)
    fs = np.concatenate([pad_s, feat], axis=0)
    cs = np.concatenate([np.zeros((1, S, C), dtype=np.float32), np.cumsum(fs, axis=0)], axis=0)

    idx = np.asarray(indices)
    # Fast bins
    fast_bins = []
    for k in range(12):
        sl = np.stack([ff[idx + k * 6 + j] for j in range(6)], axis=0).mean(axis=0)
        fast_bins.append(sl)
    X_fast = np.stack(fast_bins, axis=1).astype(np.float32)  # (N, 12, S, C)

    # Slow bins via cumsum
    slow_bins = []
    for k in range(12):
        s0 = idx + k * 72
        s1 = s0 + 72
        sl = (cs[s1] - cs[s0]) / 72.0
        slow_bins.append(sl)
    X_slow = np.stack(slow_bins, axis=1).astype(np.float32)  # (N, 12, S, C)
    return X_fast, X_slow


class MultiScaleLeakDataset(Dataset):
    def __init__(self, split, manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False):
        self.Xf_list, self.Xs_list, self.yd_list, self.yxy_list = [], [], [], []
        self.add_noise = add_noise

        p_cols = [f"P_{c}" for c in p_nom_df.columns]
        p_nom_arr = p_nom_df.values.astype(np.float32)
        sub = manifest_df[manifest_df["split"] == split]

        for _, row in sub.iterrows():
            sid = row["scenario_id"]
            df = pd.read_parquet(os.path.join(AUG_DIR, "timeseries", f"{sid}.parquet"))
            P_arr = df[p_cols].values.astype(np.float32)
            day_off = pd.Timestamp(df["timestamp"].iloc[0]).weekday() * 288
            feat = compute_features(P_arr, p_nom_arr, day_offset_steps=day_off)

            y_det = np.zeros(len(df), dtype=np.float32)
            y_xy = np.zeros((len(df), 2), dtype=np.float32)

            lbl_path = os.path.join(AUG_DIR, "leak_labels", f"{sid}.parquet")
            if os.path.exists(lbl_path):
                ldf = pd.read_parquet(lbl_path)
                col_det = "leak_detectable" if "leak_detectable" in ldf.columns else "leak_active"
                ldf_act = ldf[(ldf[col_det] == 1) & (ldf["leak_rate_m3h"] >= 1.5)].copy()
                if len(ldf_act) > 0:
                    ldf_act["ts_dt"] = pd.to_datetime(ldf_act["timestamp"])
                    ldf_act["onset_dt"] = pd.to_datetime(ldf_act["leak_onset_time"])
                    age_h = (ldf_act["ts_dt"] - ldf_act["onset_dt"]).dt.total_seconds() / 3600.0
                    # Onset/growth window up to 96h so incipient leaks are covered
                    ldf_onset = ldf_act[(age_h >= 0) & (age_h <= 96.0)]
                    dom = ldf_onset.sort_values("leak_rate_m3h", ascending=False).drop_duplicates("timestamp")
                    ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
                    for _, lrow in dom.iterrows():
                        ti = ts_to_idx.get(lrow["timestamp"])
                        pid = lrow["leak_pipe_id"]
                        if ti is not None and pid in pipe_coords:
                            y_det[ti] = 1.0
                            y_xy[ti] = (pipe_coords[pid] - c_min) / c_scale

            sel = np.arange(288, len(df), sample_step)
            xf, xs = make_multiscale_windows(feat, sel)
            self.Xf_list.append(xf)
            self.Xs_list.append(xs)
            self.yd_list.append(y_det[sel])
            self.yxy_list.append(y_xy[sel])

        self.Xf = np.concatenate(self.Xf_list, axis=0)
        self.Xs = np.concatenate(self.Xs_list, axis=0)
        self.y_det = np.concatenate(self.yd_list, axis=0)
        self.y_xy = np.concatenate(self.yxy_list, axis=0)

    def __len__(self):
        return len(self.Xf)

    def __getitem__(self, idx):
        xf = self.Xf[idx].copy()
        xs = self.Xs[idx].copy()
        if self.add_noise:
            xf += np.random.normal(0.0, 0.015, size=xf.shape).astype(np.float32)
            xs += np.random.normal(0.0, 0.010, size=xs.shape).astype(np.float32)
        return (
            torch.from_numpy(xf),
            torch.from_numpy(xs),
            torch.tensor(self.y_det[idx], dtype=torch.float32),
            torch.from_numpy(self.y_xy[idx]),
        )


class MultiScaleSTGCN(nn.Module):
    def __init__(self, A_norm, sensor_coords_norm):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_norm, dtype=torch.float32))
        self.register_buffer("coords", torch.tensor(sensor_coords_norm, dtype=torch.float32))

        self.gru_fast = nn.GRU(input_size=2, hidden_size=32, num_layers=1, batch_first=True)
        self.gru_slow = nn.GRU(input_size=2, hidden_size=32, num_layers=1, batch_first=True)

        self.gcn1 = nn.Linear(64, 64)
        self.gcn2 = nn.Linear(64, 64)
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)

        self.det_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )
        self.loc_attn = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, xf, xs):
        B, T, S, C = xf.shape
        _, hf = self.gru_fast(xf.permute(0, 2, 1, 3).reshape(B * S, T, C))
        _, hs = self.gru_slow(xs.permute(0, 2, 1, 3).reshape(B * S, T, C))
        h = torch.cat([hf.squeeze(0), hs.squeeze(0)], dim=-1).reshape(B, S, 64)

        h = h + torch.relu(self.norm1(self.gcn1(torch.matmul(self.A, h))))
        h = h + torch.relu(self.norm2(self.gcn2(torch.matmul(self.A, h))))

        h_global = torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=-1)
        det_logit = self.det_head(h_global).squeeze(-1)

        attn_w = torch.softmax(self.loc_attn(h).squeeze(-1), dim=-1)
        xy_norm = torch.matmul(attn_w, self.coords)
        return det_logit, xy_norm, attn_w


def predict_series(model, feat, batch_size=512):
    all_idx = np.arange(len(feat))
    probs, xys = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(all_idx), batch_size):
            xf, xs = make_multiscale_windows(feat, all_idx[i : i + batch_size])
            dl, xy, _ = model(torch.from_numpy(xf).to(DEVICE), torch.from_numpy(xs).to(DEVICE))
            probs.append(torch.sigmoid(dl).cpu().numpy())
            xys.append(xy.cpu().numpy())
    return np.concatenate(probs), np.concatenate(xys)


def extract_alarms(prob_series, thr, min_consec=12, cooldown_days=5):
    trig = (prob_series > thr).rolling(min_consec).sum() >= min_consec
    alarms, last_a = [], pd.Timestamp("2000-01-01")
    for ts, v in trig.items():
        if v and (ts - last_a) > pd.Timedelta(days=cooldown_days):
            alarms.append(ts)
            last_a = ts
    return alarms


def main():
    print(f"Device: {DEVICE}")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sens_df = pd.read_pickle(os.path.join(OUT_DIR, "sensitivity_matrix_peak.pkl"))[p_nom_df.columns]
    sensor_coords, A_norm, pipe_coords, c_min, c_scale = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))
    print("Loading Multi-Scale train/val datasets (293 scenarios)...")
    train_ds = MultiScaleLeakDataset("train", manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=True)
    val_ds = MultiScaleLeakDataset("val", manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False)
    print(f"Train samples: {len(train_ds)} (pos={train_ds.y_det.mean()*100:.1f}%), Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = MultiScaleSTGCN(A_norm, sensor_coords_norm).to(DEVICE)
    pos_w = torch.tensor([(1.0 - train_ds.y_det.mean()) / max(train_ds.y_det.mean(), 1e-4)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    loc_loss_fn = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

    best_val_loss = float("inf")
    best_state = None
    for epoch in range(1, 21):
        model.train()
        tr_loss = 0.0
        for xf, xs, yd, yxy in train_loader:
            xf, xs, yd, yxy = xf.to(DEVICE), xs.to(DEVICE), yd.to(DEVICE), yxy.to(DEVICE)
            opt.zero_grad()
            dl, xy, _ = model(xf, xs)
            l_det = bce(dl, yd)
            mask = yd > 0.5
            l_loc = (loc_loss_fn(xy, yxy).mean(dim=-1) * mask).sum() / (mask.sum() + 1e-6)
            loss = l_det + 2.0 * l_loc
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(xf)
        sched.step()
        tr_loss /= len(train_ds)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xf, xs, yd, yxy in val_loader:
                xf, xs, yd, yxy = xf.to(DEVICE), xs.to(DEVICE), yd.to(DEVICE), yxy.to(DEVICE)
                dl, xy, _ = model(xf, xs)
                l_det = bce(dl, yd)
                mask = yd > 0.5
                l_loc = (loc_loss_fn(xy, yxy).mean(dim=-1) * mask).sum() / (mask.sum() + 1e-6)
                va_loss += (l_det + 2.0 * l_loc).item() * len(xf)
        va_loss /= len(val_ds)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 4 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d}/20 | Train Loss={tr_loss:.4f} | Val Loss={va_loss:.4f}")

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT_DIR, "multiscale_localizer_model.pt"))

    # --- REAL-DATA EVALUATION (2018-supervised calibration) ---
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat18 = compute_features(p18_raw, p_nom_df.values.astype(np.float32), day_offset_steps=0, static_offset=static_offset)
    feat19 = compute_features(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)

    prob18, _ = predict_series(model, feat18)
    prob19, xy19_norm = predict_series(model, feat19)
    ps18 = pd.Series(prob18, index=p18.index)
    ps19 = pd.Series(prob19, index=p19.index)

    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    best_thr, best_consec, best_f1 = 0.85, 12, -1.0
    print("\n=== CALIBRATION ON 2018 H2 (2018-SUPERVISED) ===")
    for consec in [6, 12, 24]:
        for thr in [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]:
            al = extract_alarms(ps18.loc["2018-07-01":], thr, min_consec=consec, cooldown_days=5)
            ev = evaluate_alarms(al, leaks_18_h2, match_days=7.0, index_range=p18.loc["2018-07-01":].index)
            if ev["f1"] > best_f1:
                best_f1, best_thr, best_consec = ev["f1"], thr, consec
    print(f"  Selected from 2018 H2: prob > {best_thr}, consec={best_consec} (2018 H2 F1={100*best_f1:.1f}%)")

    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()
    al_19 = extract_alarms(ps19, best_thr, min_consec=best_consec, cooldown_days=5)
    print(f"\n=== HOLD-OUT TEST ON 2019 REAL DATA (prob > {best_thr}, consec={best_consec}; single-shot unverified) ===")
    for w_lbl, md in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
        ev = evaluate_alarms(al_19, leaks_19, match_days=md, index_range=p19.index)
        ci_r = wilson_ci(ev["tp"], len(leaks_19))
        print(f"  Win={w_lbl:>3} | TP={ev['tp']:2d}/19, FP={ev['fp']:2d} | Rec={100*ev['recall']:5.1f}% CI=[{100*ci_r[0]:.1f}%,{100*ci_r[1]:.1f}%] | Prec={100*ev['precision']:5.1f}% | F1={100*ev['f1']:5.1f}% (Rand={100*ev['rand_f1']:5.1f}%)")

    # Physics-Guided Localization: ST-GCN spatial prior x Sensitivity Cosine Similarity
    xy19_m = xy19_norm * c_scale + c_min
    pipe_ids = list(sens_df.index)
    pipe_xy_arr = np.array([pipe_coords[pid] for pid in pipe_ids], dtype=np.float32)
    sens_mat = sens_df.values.astype(np.float32)
    # Orient sensitivity vectors to match negative pressure drop direction
    if sens_mat.mean() > 0:
        sens_mat = -sens_mat
    sens_norm = sens_mat / (np.linalg.norm(sens_mat, axis=1, keepdims=True) + 1e-8)

    errs_raw, errs_phys = [], []
    print("\n=== 2019 LOCALIZATION: ST-GCN RAW vs ST-GCN + PHYSICS ===")
    for _, row in leaks_19.iterrows():
        pid = row["linkID"]
        true_xy = pipe_coords[pid]
        t_eval = min(row["startTime"] + pd.Timedelta(hours=6), row["endTime"])
        ti = p19.index.get_indexer([t_eval], method="nearest")[0]
        pred_xy = xy19_m[ti]
        e_raw = float(np.linalg.norm(pred_xy - true_xy))

        # Observed drop vector (average over last 3h of ch0/ch1)
        obs = feat19[max(0, ti - 36) : ti + 1, :, 0].mean(axis=0)
        obs_norm = obs / (np.linalg.norm(obs) + 1e-8)
        cos_sim = sens_norm @ obs_norm  # (905,)
        dist_prior = np.exp(-((np.linalg.norm(pipe_xy_arr - pred_xy, axis=1)) ** 2) / (2 * 450.0**2))
        score = np.maximum(cos_sim, 0.0) * dist_prior
        best_pipe = pipe_ids[int(np.argmax(score))]
        e_phys = float(np.linalg.norm(pipe_coords[best_pipe] - true_xy))

        errs_raw.append(e_raw)
        errs_phys.append(e_phys)
        print(f"  True={pid:>4} ({row['leakType'][:5]:>5}) | Raw={e_raw:6.1f}m | +Physics={e_phys:6.1f}m (Pred={best_pipe:>4})")

    print(f"\n  ST-GCN Raw @6h      -> Median: {np.median(errs_raw):.1f} m | Mean: {np.mean(errs_raw):.1f} m")
    print(f"  ST-GCN +Physics @6h -> Median: {np.median(errs_phys):.1f} m | Mean: {np.mean(errs_phys):.1f} m")


if __name__ == "__main__":
    main()
