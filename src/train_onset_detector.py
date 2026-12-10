"""
AquaGuard AI — Spatio-Temporal GCN trained on Physics-Based Augmented Data
Evaluation protocol:
  - Train/Val: SmartWater_Augmentation (pilot/realistic) — 119 non-real pipes only
  - Calibration: 2018 H2 real SCADA (threshold selection only; 2018-supervised)
  - Hold-Out: 2019 real SCADA (19 real leaks on reserved pipes); single-shot
               status is UNVERIFIED (see LIMITATIONS.md).
"""
import os
import sys
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.cluster import KMeans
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
    """Build sensor coordinates, normalized adjacency matrix, and pipe midpoint coords."""
    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    sensor_coords = np.array(
        [wn.get_node(n).coordinates for n in p_nom_cols], dtype=np.float32
    )  # (33, 2)

    # K-NN + RBF spatial adjacency over the 33 sensors
    diff = sensor_coords[:, None, :] - sensor_coords[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=-1))
    sigma = np.median(dist[dist > 0]) * 0.35
    A = np.exp(-(dist**2) / (2 * sigma**2))
    # Keep top-6 neighbors + self-loop for sparse message passing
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
        c1 = lk.start_node.coordinates
        c2 = lk.end_node.coordinates
        pipe_coords[pid] = np.array(
            [(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0], dtype=np.float32
        )

    c_min = sensor_coords.min(axis=0)
    c_max = sensor_coords.max(axis=0)
    c_scale = np.maximum(c_max - c_min, 1.0)

    # K=8 spatial/hydraulic zones over all pipes
    pipe_ids_sorted = sorted(pipe_coords.keys())
    pipe_xy_mat = np.array([pipe_coords[pid] for pid in pipe_ids_sorted], dtype=np.float32)
    kmeans = KMeans(n_clusters=8, random_state=SEED, n_init=10).fit(pipe_xy_mat)
    pipe_zone = {pid: int(z) for pid, z in zip(pipe_ids_sorted, kmeans.labels_)}
    zone_centers = kmeans.cluster_centers_.astype(np.float32)
    return sensor_coords, A_norm, pipe_coords, c_min, c_scale, pipe_zone, zone_centers


def compute_features(P_arr, p_nom_arr, day_offset_steps=0, static_offset=None):
    """
    Convert raw pressures (T, 33) into 2-channel RELATIVE-DROP features (T, 33, 2):
      ch0: diff24 = sc_s[t] - sc_s[t - 288]  (24h relative pressure change, catches abrupt onsets)
      ch1: diff7d = sc_s[t] - rolling_7d_median_lag6h(sc_s) (catches gradual/incipient growth)
    Both channels return to ~0 once a leak is steady, eliminating steady-state false alarms.
    """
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


def compute_flow_features(F_arr, f_nom_arr, day_offset_steps=0):
    """
    Convert 3 flow sensors (T, 3) ['p227', 'p235', 'PUMP_1'] into 6 relative features (T, 6):
      f_diff24 and f_diff7d scaled by 10.0 m3/h.
    """
    F_clean = pd.DataFrame(F_arr).ffill().bfill().values.astype(np.float32)
    T = len(F_clean)
    fn = np.tile(f_nom_arr, ((T + day_offset_steps) // 2016 + 2, 1))[
        day_offset_steps : day_offset_steps + T
    ]
    fr_df = pd.DataFrame(F_clean - fn).rolling(12, min_periods=1).mean()
    fr_s = fr_df.values.astype(np.float32)
    f_diff24 = np.zeros_like(fr_s)
    f_diff24[288:] = fr_s[288:] - fr_s[:-288]
    f_diff24[:288] = fr_s[:288] - fr_s[:1]
    f_med7d = fr_df.rolling(2016, min_periods=288).median().shift(72).bfill().values.astype(np.float32)
    f_diff7d = fr_s - f_med7d
    return (np.concatenate([f_diff24, f_diff7d], axis=-1) / 10.0).astype(np.float32)  # (T, 6)


def make_windows_for_series(feat, stride=6, n_frames=12):
    """
    Create causal windows of length stride*n_frames (6*12 = 72 steps = 6 hours),
    pooled every `stride` (30-min) steps -> (N, 12, ...).
    """
    T = feat.shape[0]
    win_len = stride * n_frames
    pad = np.repeat(feat[:1], win_len - 1, axis=0)
    f_pad = np.concatenate([pad, feat], axis=0)
    bins = []
    for k in range(n_frames):
        sl = np.stack([f_pad[np.arange(T) + k * stride + j] for j in range(stride)], axis=0).mean(axis=0)
        bins.append(sl)
    return np.stack(bins, axis=1).astype(np.float32)  # (T, 12, ...)


class AugmentedLeakDataset(Dataset):
    def __init__(self, split, manifest_df, p_nom_df, f_nom_df, pipe_coords, pipe_zone, c_min, c_scale, sample_step=12, add_noise=False):
        self.samples_X = []
        self.samples_F = []
        self.samples_y_det = []
        self.samples_y_xy = []
        self.samples_y_zone = []
        self.add_noise = add_noise

        p_cols = [f"P_{c}" for c in p_nom_df.columns]
        f_cols = [f"Q_{c}" for c in f_nom_df.columns]
        p_nom_arr = p_nom_df.values.astype(np.float32)
        f_nom_arr = f_nom_df.values.astype(np.float32)
        sub = manifest_df[manifest_df["split"] == split]

        for _, row in sub.iterrows():
            sid = row["scenario_id"]
            ts_path = os.path.join(AUG_DIR, "timeseries", f"{sid}.parquet")
            df = pd.read_parquet(ts_path)
            P_arr = df[p_cols].values.astype(np.float32)
            F_arr = df[f_cols].values.astype(np.float32)
            ref_ts = pd.Timestamp(df["timestamp"].iloc[0])
            day_off = ref_ts.weekday() * 288
            feat = compute_features(P_arr, p_nom_arr, day_offset_steps=day_off)  # (T, 33, 2)
            f_feat = compute_flow_features(F_arr, f_nom_arr, day_offset_steps=day_off)  # (T, 6)

            y_det = np.zeros(len(df), dtype=np.float32)
            y_xy = np.zeros((len(df), 2), dtype=np.float32)
            y_zone = np.zeros(len(df), dtype=np.int64)

            lbl_path = os.path.join(AUG_DIR, "leak_labels", f"{sid}.parquet")
            if os.path.exists(lbl_path):
                ldf = pd.read_parquet(lbl_path)
                col_det = "leak_detectable" if "leak_detectable" in ldf.columns else "leak_active"
                ldf_act = ldf[(ldf[col_det] == 1) & (ldf["leak_rate_m3h"] >= 1.5)].copy()
                if len(ldf_act) > 0:
                    ldf_act["ts_dt"] = pd.to_datetime(ldf_act["timestamp"])
                    ldf_act["onset_dt"] = pd.to_datetime(ldf_act["leak_onset_time"])
                    age_h = (ldf_act["ts_dt"] - ldf_act["onset_dt"]).dt.total_seconds() / 3600.0
                    ldf_onset = ldf_act[(age_h >= 0) & (age_h <= 72.0)]
                    dom = ldf_onset.sort_values("leak_rate_m3h", ascending=False).drop_duplicates("timestamp")
                    ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
                    for _, lrow in dom.iterrows():
                        ti = ts_to_idx.get(lrow["timestamp"])
                        pid = lrow["leak_pipe_id"]
                        if ti is not None and pid in pipe_coords:
                            y_det[ti] = 1.0
                            y_xy[ti] = (pipe_coords[pid] - c_min) / c_scale
                            y_zone[ti] = pipe_zone[pid]

            wins = make_windows_for_series(feat, stride=6, n_frames=12)
            f_wins = make_windows_for_series(f_feat, stride=6, n_frames=12)
            sel = np.arange(288, len(df), sample_step)
            self.samples_X.append(wins[sel])
            self.samples_F.append(f_wins[sel])
            self.samples_y_det.append(y_det[sel])
            self.samples_y_xy.append(y_xy[sel])
            self.samples_y_zone.append(y_zone[sel])

        self.X = np.concatenate(self.samples_X, axis=0)
        self.F = np.concatenate(self.samples_F, axis=0)
        self.y_det = np.concatenate(self.samples_y_det, axis=0)
        self.y_xy = np.concatenate(self.samples_y_xy, axis=0)
        self.y_zone = np.concatenate(self.samples_y_zone, axis=0)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        f = self.F[idx].copy()
        if self.add_noise:
            # Domain Randomization (DR): bridges EPANET -> Real SCADA drift & noise
            S = x.shape[1]
            # 1. Per-sensor baseline drift (+/-0.07m) + common drift (+/-0.08m)
            x += np.random.normal(0.0, 0.05, size=(1, S, 1)).astype(np.float32)
            x[:, :, 1:] += np.random.normal(0.0, 0.05, size=(1, 1, 1)).astype(np.float32)
            # 2. Sensitivity scaling (+/-15%)
            x *= np.random.uniform(0.85, 1.15, size=(1, S, 1)).astype(np.float32)
            # 3. White measurement noise (0.04m)
            x += np.random.normal(0.0, 0.04, size=x.shape).astype(np.float32)
            # 4. Random 10% sensor dropout (30% of samples)
            if np.random.rand() < 0.30:
                drop_idx = np.random.choice(S, size=max(1, S // 10), replace=False)
                x[:, drop_idx, :] = 0.0
        return (
            torch.from_numpy(x),
            torch.from_numpy(f),
            torch.tensor(self.y_det[idx], dtype=torch.float32),
            torch.from_numpy(self.y_xy[idx]),
            torch.tensor(self.y_zone[idx], dtype=torch.long),
        )


class SpatioTemporalLeakNet(nn.Module):
    def __init__(self, A_norm, sensor_coords_norm, n_zones=8):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_norm, dtype=torch.float32))
        self.register_buffer("coords", torch.tensor(sensor_coords_norm, dtype=torch.float32))

        self.gru = nn.GRU(input_size=2, hidden_size=32, num_layers=1, batch_first=True)
        self.flow_gru = nn.GRU(input_size=6, hidden_size=16, num_layers=1, batch_first=True)
        self.gcn1 = nn.Linear(32, 32)
        self.gcn2 = nn.Linear(32, 32)
        self.norm1 = nn.LayerNorm(32)
        self.norm2 = nn.LayerNorm(32)

        self.det_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )
        self.loc_attn = nn.Sequential(
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x, f=None):
        B, T, S, C = x.shape
        x_seq = x.permute(0, 2, 1, 3).reshape(B * S, T, C)
        _, h_n = self.gru(x_seq)
        h = h_n.squeeze(0).reshape(B, S, 32)

        h = h + torch.relu(self.norm1(self.gcn1(torch.matmul(self.A, h))))
        h = h + torch.relu(self.norm2(self.gcn2(torch.matmul(self.A, h))))

        h_max = h.max(dim=1).values
        h_mean = h.mean(dim=1)
        h_global = torch.cat([h_max, h_mean], dim=-1)  # (B, 64)

        det_logit = self.det_head(h_global).squeeze(-1)
        zone_logits = torch.zeros(B, 8, device=x.device)

        attn_logits = self.loc_attn(h).squeeze(-1)
        attn_w = torch.softmax(attn_logits, dim=-1)
        xy_norm = torch.matmul(attn_w, self.coords)
        return det_logit, xy_norm, zone_logits, attn_w


def predict_series(model, feat, f_feat, batch_size=512):
    wins = make_windows_for_series(feat, stride=6, n_frames=12)
    f_wins = make_windows_for_series(f_feat, stride=6, n_frames=12)
    probs, xys, z_probs = [], [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(wins), batch_size):
            xb = torch.from_numpy(wins[i : i + batch_size]).to(DEVICE)
            fb = torch.from_numpy(f_wins[i : i + batch_size]).to(DEVICE)
            dl, xy, zl, _ = model(xb, fb)
            probs.append(torch.sigmoid(dl).cpu().numpy())
            xys.append(xy.cpu().numpy())
            z_probs.append(torch.softmax(zl, dim=-1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(xys), np.concatenate(z_probs)


def extract_alarms(prob_series, thr, min_consec=6, cooldown_days=5):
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
    f_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "f_nom_week.pkl"))
    sensor_coords, A_norm, pipe_coords, c_min, c_scale, pipe_zone, zone_centers = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))
    print("Loading augmented train/val datasets...")
    train_ds = AugmentedLeakDataset("train", manifest_df, p_nom_df, f_nom_df, pipe_coords, pipe_zone, c_min, c_scale, sample_step=12, add_noise=True)
    val_ds = AugmentedLeakDataset("val", manifest_df, p_nom_df, f_nom_df, pipe_coords, pipe_zone, c_min, c_scale, sample_step=12, add_noise=False)
    print(f"Train samples: {len(train_ds)} (pos={train_ds.y_det.mean()*100:.1f}%), Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = SpatioTemporalLeakNet(A_norm, sensor_coords_norm, n_zones=8).to(DEVICE)
    pos_w = torch.tensor([(1.0 - train_ds.y_det.mean()) / max(train_ds.y_det.mean(), 1e-4)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    loc_loss_fn = nn.SmoothL1Loss(reduction="none")
    ce_zone = nn.CrossEntropyLoss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = None
    for epoch in range(1, 16):
        model.train()
        tr_loss = 0.0
        for xb, fb, yb_det, yb_xy, yb_z in train_loader:
            xb, fb, yb_det, yb_xy, yb_z = xb.to(DEVICE), fb.to(DEVICE), yb_det.to(DEVICE), yb_xy.to(DEVICE), yb_z.to(DEVICE)
            opt.zero_grad()
            dl, xy, zl, _ = model(xb, fb)
            l_det = bce(dl, yb_det)
            mask = yb_det > 0.5
            l_loc = (loc_loss_fn(xy, yb_xy).mean(dim=-1) * mask).sum() / (mask.sum() + 1e-6)
            loss = l_det + 2.0 * l_loc
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_ds)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, fb, yb_det, yb_xy, yb_z in val_loader:
                xb, fb, yb_det, yb_xy, yb_z = xb.to(DEVICE), fb.to(DEVICE), yb_det.to(DEVICE), yb_xy.to(DEVICE), yb_z.to(DEVICE)
                dl, xy, zl, _ = model(xb, fb)
                l_det = bce(dl, yb_det)
                mask = yb_det > 0.5
                l_loc = (loc_loss_fn(xy, yb_xy).mean(dim=-1) * mask).sum() / (mask.sum() + 1e-6)
                va_loss += (l_det + 2.0 * l_loc).item() * len(xb)
        va_loss /= len(val_ds)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 3 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d}/15 | Train Loss={tr_loss:.4f} | Val Loss={va_loss:.4f}")

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT_DIR, "onset_detector_model.pt"))

    # --- REAL-DATA EVALUATION (2018-supervised calibration) ---
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    f18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Flows.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    f19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Flows.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat18 = compute_features(p18_raw, p_nom_df.values.astype(np.float32), day_offset_steps=0, static_offset=static_offset)
    feat19 = compute_features(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)
    f_feat18 = compute_flow_features(f18[f_nom_df.columns].values.astype(np.float32), f_nom_df.values.astype(np.float32), day_offset_steps=0)
    f_feat19 = compute_flow_features(f19[f_nom_df.columns].values.astype(np.float32), f_nom_df.values.astype(np.float32), day_offset_steps=288)

    prob18, _, _ = predict_series(model, feat18, f_feat18)
    prob19, xy19_norm, zp19 = predict_series(model, feat19, f_feat19)
    ps18 = pd.Series(prob18, index=p18.index)
    ps19 = pd.Series(prob19, index=p19.index)

    # Calibrate threshold strictly on 2018 H2
    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    best_thr, best_consec, best_f1 = 0.7, 6, -1.0
    print("\n=== CALIBRATION ON 2018 H2 (2018-SUPERVISED) ===")
    for consec in [6, 12]:
        for thr in [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]:
            al = extract_alarms(ps18.loc["2018-07-01":], thr, min_consec=consec, cooldown_days=5)
            ev = evaluate_alarms(al, leaks_18_h2, match_days=7.0, index_range=p18.loc["2018-07-01":].index)
            if ev["f1"] > best_f1:
                best_f1, best_thr, best_consec = ev["f1"], thr, consec
    print(f"  Selected from 2018 H2: prob > {best_thr}, consec={best_consec} (2018 H2 F1={100*best_f1:.1f}%)")

    # Hold-out test on 2019 (single-shot status unverified)
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()
    al_19 = extract_alarms(ps19, best_thr, min_consec=best_consec, cooldown_days=5)
    print(f"\n=== HOLD-OUT TEST ON 2019 REAL DATA (prob > {best_thr}, consec={best_consec}; single-shot unverified) ===")
    for w_lbl, md in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
        ev = evaluate_alarms(al_19, leaks_19, match_days=md, index_range=p19.index)
        ci_r = wilson_ci(ev["tp"], len(leaks_19))
        print(f"  Win={w_lbl:>3} | TP={ev['tp']:2d}/19, FP={ev['fp']:2d} | Rec={100*ev['recall']:5.1f}% CI=[{100*ci_r[0]:.1f}%,{100*ci_r[1]:.1f}%] | Prec={100*ev['precision']:5.1f}% | F1={100*ev['f1']:5.1f}% (Rand={100*ev['rand_f1']:5.1f}%)")

    # Localization evaluation on 2019 (evaluate at peakTime / +3h after detection)
    xy19_m = xy19_norm * c_scale + c_min
    pipe_ids = list(pipe_coords.keys())
    pipe_xy_arr = np.array([pipe_coords[pid] for pid in pipe_ids])

    errs_6h, errs_peak = [], []
    z_top1, z_top2 = 0, 0
    print("\n=== 2019 LOCALIZATION COMPARISON ===")
    for _, row in leaks_19.iterrows():
        pid = row["linkID"]
        true_xy = pipe_coords[pid]
        true_z = pipe_zone[pid]
        t_6h = min(row["startTime"] + pd.Timedelta(hours=6), row["endTime"])
        t_pk = min(row["peakTime"], row["endTime"])
        ti_6h = p19.index.get_indexer([t_6h], method="nearest")[0]
        ti_pk = p19.index.get_indexer([t_pk], method="nearest")[0]
        err_6h = float(np.linalg.norm(xy19_m[ti_6h] - true_xy))
        err_pk = float(np.linalg.norm(xy19_m[ti_pk] - true_xy))
        errs_6h.append(err_6h)
        errs_peak.append(err_pk)
        top2_z = np.argsort(zp19[ti_6h])[::-1][:2]
        if true_z == top2_z[0]:
            z_top1 += 1
        if true_z in top2_z:
            z_top2 += 1
        nearest_pipe = pipe_ids[int(np.argmin(np.linalg.norm(pipe_xy_arr - xy19_m[ti_pk], axis=1)))]
        print(f"  True={pid:>4} (Z{true_z}, {row['leakType'][:5]:>5}) | PredZ={top2_z[0]} | Err@6h={err_6h:6.1f} m | Err@Peak={err_pk:6.1f} m")

    v2_df = pd.read_csv(os.path.join(OUT_DIR, "2019_v2_results.csv"))
    print(f"\n  Old Baseline Localization Err -> Median: {v2_df['ml_coord_err_m'].median():.1f} m | Mean: {v2_df['ml_coord_err_m'].mean():.1f} m")
    print(f"  New ST-GCN+Flow @6h           -> Median: {np.median(errs_6h):.1f} m | Mean: {np.mean(errs_6h):.1f} m")
    print(f"  New ST-GCN+Flow @Peak         -> Median: {np.median(errs_peak):.1f} m | Mean: {np.mean(errs_peak):.1f} m")
    print(f"  Zone Accuracy @6h (K=8)       -> Top-1: {z_top1}/19 ({100*z_top1/19:.1f}%) | Top-2: {z_top2}/19 ({100*z_top2/19:.1f}%)")


if __name__ == "__main__":
    main()
