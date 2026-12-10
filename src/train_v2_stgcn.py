"""
AquaGuard AI — V2 Multi-Scale ST-GCN (Dual Localization, Anti-Overfitting)
Protocol:
  - Train:       realistic_v2 'train' (206 scenarios, real BattLeDIM pipes excluded)
  - Early Stop:  realistic_v2 'val'   (43 unseen-pipe scenarios)
  - Held-Out:    realistic_v2 'test'  (44 unseen-pipe scenarios)
  - Calibrate:   2018 H2 real SCADA (threshold & consec selection; 2018-supervised)
  - Hold-Out:    2019 real SCADA (19 real leaks on reserved pipes); single-shot
                 status is UNVERIFIED (see LIMITATIONS.md).
"""
import os
import sys
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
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


def compute_features_v2(P_arr, p_nom_arr, A_norm, day_offset_steps=0, static_offset=None):
    """
    Strictly causal 5-channel physical features (T, 33, 5) with ZERO future leakage (no bfill):
      ch0: diff6h       = sc_s[t] - sc_s[t - 72]
      ch1: diff24h      = sc_s[t] - sc_s[t - 288]
      ch2: diff72h      = sc_s[t] - causal_median_72h_lag2h(sc_s)
      ch3: diff7d       = sc_s[t] - causal_median_7d_lag6h(sc_s)
      ch4: spatial_grad = sc_s[t] - (sc_s[t] @ A_norm.T)
    """
    T = len(P_arr)
    pn = np.tile(p_nom_arr, ((T + day_offset_steps) // 2016 + 2, 1))[
        day_offset_steps : day_offset_steps + T
    ].astype(np.float32)

    P_ff = pd.DataFrame(P_arr).ffill().values.astype(np.float32)
    nan_mask = np.isnan(P_ff)
    if nan_mask.any():
        P_ff[nan_mask] = pn[nan_mask]

    pr = P_ff - pn
    sc = pr - np.median(pr, axis=1, keepdims=True)
    if static_offset is not None:
        sc = sc - static_offset

    sc_df = pd.DataFrame(sc).rolling(6, min_periods=1).mean()
    sc_s = sc_df.values.astype(np.float32)

    diff6h = np.zeros_like(sc_s)
    diff6h[72:] = sc_s[72:] - sc_s[:-72]

    diff24h = np.zeros_like(sc_s)
    diff24h[288:] = sc_s[288:] - sc_s[:-288]

    med72h = sc_df.rolling(864, min_periods=1).median().shift(24).fillna(0.0).values.astype(np.float32)
    diff72h = sc_s - med72h

    med7d = sc_df.rolling(2016, min_periods=1).median().shift(72).fillna(0.0).values.astype(np.float32)
    diff7d = sc_s - med7d

    spatial_grad = sc_s - (sc_s @ A_norm.T)

    feat = np.stack([diff6h, diff24h, diff72h, diff7d, spatial_grad], axis=-1).astype(np.float32)
    return np.clip(feat, -10.0, 10.0)


def make_multiscale_windows(feat, indices):
    """Causal fast (6h: 12 x 30m) and slow (72h: 12 x 6h) windows at `indices`."""
    T, S, C = feat.shape
    pad_f = np.repeat(feat[:1], 71, axis=0)
    ff = np.concatenate([pad_f, feat], axis=0)
    pad_s = np.repeat(feat[:1], 863, axis=0)
    fs = np.concatenate([pad_s, feat], axis=0)
    cs = np.concatenate([np.zeros((1, S, C), dtype=np.float32), np.cumsum(fs, axis=0)], axis=0)

    idx = np.asarray(indices)
    fast_bins = [
        np.stack([ff[idx + k * 6 + j] for j in range(6)], axis=0).mean(axis=0)
        for k in range(12)
    ]
    X_fast = np.stack(fast_bins, axis=1).astype(np.float32)

    slow_bins = [
        (cs[idx + k * 72 + 72] - cs[idx + k * 72]) / 72.0
        for k in range(12)
    ]
    X_slow = np.stack(slow_bins, axis=1).astype(np.float32)
    return X_fast, X_slow


class LeakDatasetV2(Dataset):
    def __init__(self, split, manifest_df, p_nom_df, A_norm, sensor_coords_norm, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False):
        self.Xf_list, self.Xs_list, self.yd_list, self.yxy_list, self.yatt_list = [], [], [], [], []
        self.add_noise = add_noise

        p_cols = [f"P_{c}" for c in p_nom_df.columns]
        p_nom_arr = p_nom_df.values.astype(np.float32)
        sub = manifest_df[manifest_df["split"] == split]

        for _, row in sub.iterrows():
            sid = row["scenario_id"]
            df = pd.read_parquet(os.path.join(AUG_DIR, "timeseries", f"{sid}.parquet"))
            P_arr = df[p_cols].values.astype(np.float32)
            day_off = pd.Timestamp(df["timestamp"].iloc[0]).weekday() * 288
            feat = compute_features_v2(P_arr, p_nom_arr, A_norm, day_offset_steps=day_off)

            y_det = np.zeros(len(df), dtype=np.float32)
            y_xy = np.zeros((len(df), 2), dtype=np.float32)
            y_att = np.full((len(df), len(sensor_coords_norm)), 1.0 / len(sensor_coords_norm), dtype=np.float32)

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
                    dom = ldf_onset.sort_values("leak_rate_m3h", ascending=False).drop_duplicates("timestamp")
                    ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
                    for _, lrow in dom.iterrows():
                        ti = ts_to_idx.get(lrow["timestamp"])
                        pid = lrow["leak_pipe_id"]
                        if ti is not None and pid in pipe_coords:
                            xy_n = (pipe_coords[pid] - c_min) / c_scale
                            y_det[ti] = 1.0
                            y_xy[ti] = xy_n
                            d2 = ((sensor_coords_norm - xy_n[None, :]) ** 2).sum(axis=-1)
                            w = np.exp(-d2 / (2.0 * 0.14**2))
                            y_att[ti] = (w / (w.sum() + 1e-8)).astype(np.float32)

            sel = np.arange(288, len(df), sample_step)
            xf, xs = make_multiscale_windows(feat, sel)
            self.Xf_list.append(xf)
            self.Xs_list.append(xs)
            self.yd_list.append(y_det[sel])
            self.yxy_list.append(y_xy[sel])
            self.yatt_list.append(y_att[sel])

        self.Xf = np.concatenate(self.Xf_list, axis=0)
        self.Xs = np.concatenate(self.Xs_list, axis=0)
        self.yd = np.concatenate(self.yd_list, axis=0)
        self.yxy = np.concatenate(self.yxy_list, axis=0)
        self.yatt = np.concatenate(self.yatt_list, axis=0)

    def __len__(self):
        return len(self.Xf)

    def __getitem__(self, idx):
        xf = self.Xf[idx].copy()
        xs = self.Xs[idx].copy()
        if self.add_noise:
            S = xf.shape[1]
            # Per-sensor drift + common-mode drift + sensitivity scaling + noise + dropout
            s_drift = np.random.normal(0.0, 0.05, size=(1, S, 1)).astype(np.float32)
            c_drift = np.random.normal(0.0, 0.05, size=(1, 1, 1)).astype(np.float32)
            scale = np.random.uniform(0.85, 1.15, size=(1, S, 1)).astype(np.float32)
            xf = xf * scale + s_drift + c_drift + np.random.normal(0.0, 0.04, size=xf.shape).astype(np.float32)
            xs = xs * scale + s_drift + c_drift + np.random.normal(0.0, 0.03, size=xs.shape).astype(np.float32)
            if np.random.rand() < 0.30:
                drop_idx = np.random.choice(S, size=max(1, S // 10), replace=False)
                xf[:, drop_idx, :] = 0.0
                xs[:, drop_idx, :] = 0.0
        return (
            torch.from_numpy(xf),
            torch.from_numpy(xs),
            torch.tensor(self.yd[idx], dtype=torch.float32),
            torch.from_numpy(self.yxy[idx]),
            torch.from_numpy(self.yatt[idx]),
        )


class MultiScaleSTGCN_V2(nn.Module):
    def __init__(self, A_norm, sensor_coords_norm, in_channels=5):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_norm, dtype=torch.float32))
        self.register_buffer("coords", torch.tensor(sensor_coords_norm, dtype=torch.float32))

        self.fast_gru = nn.GRU(input_size=in_channels, hidden_size=32, num_layers=1, batch_first=True)
        self.slow_gru = nn.GRU(input_size=in_channels, hidden_size=32, num_layers=1, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(64, 48), nn.LayerNorm(48), nn.GELU())

        self.gcn1 = nn.Linear(48, 48)
        self.gcn2 = nn.Linear(48, 48)
        self.norm1 = nn.LayerNorm(48)
        self.norm2 = nn.LayerNorm(48)
        self.drop = nn.Dropout(0.25)

        self.det_head = nn.Sequential(
            nn.Linear(144, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )
        self.loc_attn = nn.Sequential(
            nn.Linear(48, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
        )

    def forward(self, xf, xs):
        B, T, S, C = xf.shape
        _, hf = self.fast_gru(xf.permute(0, 2, 1, 3).reshape(B * S, T, C))
        _, hs = self.slow_gru(xs.permute(0, 2, 1, 3).reshape(B * S, T, C))
        h = self.fuse(torch.cat([hf.squeeze(0), hs.squeeze(0)], dim=-1).reshape(B, S, 64))

        h = h + self.drop(F.gelu(self.norm1(self.gcn1(torch.matmul(self.A, h)))))
        h = h + self.drop(F.gelu(self.norm2(self.gcn2(torch.matmul(self.A, h)))))

        h_max = h.max(dim=1).values
        h_mean = h.mean(dim=1)
        h_top3 = torch.topk(h, k=3, dim=1).values.mean(dim=1)
        det_logit = self.det_head(torch.cat([h_max, h_mean, h_top3], dim=-1)).squeeze(-1)

        attn_logits = self.loc_attn(h).squeeze(-1)
        attn_w = torch.softmax(attn_logits, dim=-1)
        xy_norm = torch.matmul(attn_w, self.coords)
        return det_logit, xy_norm, attn_logits


def focal_bce_loss(logits, targets, pos_weight=1.5, gamma=1.5):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1.0 - targets) * (1.0 - p)
    w = torch.where(targets > 0.5, pos_weight, 1.0)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def predict_full_series(model, feat, batch_size=512):
    T = len(feat)
    idx = np.arange(T)
    probs, xys = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, T, batch_size):
            xf, xs = make_multiscale_windows(feat, idx[i : i + batch_size])
            dl, xy, _ = model(torch.from_numpy(xf).to(DEVICE), torch.from_numpy(xs).to(DEVICE))
            probs.append(torch.sigmoid(dl).cpu().numpy())
            xys.append(xy.cpu().numpy())
    return np.concatenate(probs), np.concatenate(xys)


def extract_alarms(prob_series, thr, consec=12, cooldown_days=5):
    trig = (prob_series > thr).rolling(consec).sum() >= consec
    alarms, last_a = [], pd.Timestamp("2000-01-01")
    for ts, v in trig.items():
        if v and (ts - last_a) > pd.Timedelta(days=cooldown_days):
            alarms.append(ts)
            last_a = ts
    return alarms


def eval_loader(model, loader, c_scale):
    model.eval()
    probs, ys, errs = [], [], []
    with torch.no_grad():
        for xf, xs, yd, yxy, _ in loader:
            xf, xs = xf.to(DEVICE), xs.to(DEVICE)
            dl, xy, _ = model(xf, xs)
            probs.append(torch.sigmoid(dl).cpu().numpy())
            ys.append(yd.numpy())
            mask = yd.numpy() > 0.5
            if mask.any():
                d = np.linalg.norm((xy.cpu().numpy()[mask] - yxy.numpy()[mask]) * c_scale, axis=-1)
                errs.append(d)
    probs = np.concatenate(probs)
    ys = np.concatenate(ys)
    auc = roc_auc_score(ys, probs) if len(np.unique(ys)) > 1 else 0.5
    med_err = float(np.median(np.concatenate(errs))) if errs else 9999.0
    return auc, med_err


def main():
    print(f"Training MultiScaleSTGCN_V2 on {DEVICE}...")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sensor_coords, A_norm, pipe_coords, c_min, c_scale = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    ckpt_path = os.path.join(OUT_DIR, "v2_stgcn_model.pt")
    if "--eval-only" in sys.argv and os.path.exists(ckpt_path):
        print(f"Loading existing checkpoint: {ckpt_path}")
        model = MultiScaleSTGCN_V2(A_norm, sensor_coords_norm, in_channels=5).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    else:
        manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))
        print("Loading realistic_v2 datasets (train/val/test)...")
        ds_tr = LeakDatasetV2("train", manifest_df, p_nom_df, A_norm, sensor_coords_norm, pipe_coords, c_min, c_scale, sample_step=12, add_noise=True)
        ds_va = LeakDatasetV2("val", manifest_df, p_nom_df, A_norm, sensor_coords_norm, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False)
        ds_te = LeakDatasetV2("test", manifest_df, p_nom_df, A_norm, sensor_coords_norm, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False)
        print(f"Samples -> train: {len(ds_tr)} (pos={int(ds_tr.yd.sum())}), val: {len(ds_va)} (pos={int(ds_va.yd.sum())}), test: {len(ds_te)} (pos={int(ds_te.yd.sum())})")

        tr_loader = DataLoader(ds_tr, batch_size=256, shuffle=True, drop_last=True)
        va_loader = DataLoader(ds_va, batch_size=512, shuffle=False)
        te_loader = DataLoader(ds_te, batch_size=512, shuffle=False)

        model = MultiScaleSTGCN_V2(A_norm, sensor_coords_norm, in_channels=5).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_score, best_state = -1e9, None
        for ep in range(1, epochs + 1):
            model.train()
            tot_loss = 0.0
            for xf, xs, yd, yxy, yatt in tr_loader:
                xf, xs = xf.to(DEVICE), xs.to(DEVICE)
                yd, yxy, yatt = yd.to(DEVICE), yxy.to(DEVICE), yatt.to(DEVICE)
                opt.zero_grad()
                dl, xy, att_logits = model(xf, xs)
                loss_det = focal_bce_loss(dl, yd, pos_weight=1.5, gamma=1.5)
                pos_m = yd > 0.5
                if pos_m.any():
                    loss_xy = F.smooth_l1_loss(xy[pos_m], yxy[pos_m])
                    loss_kl = F.kl_div(F.log_softmax(att_logits[pos_m], dim=-1), yatt[pos_m], reduction="batchmean")
                    loss = loss_det + 2.0 * loss_xy + 0.5 * loss_kl
                else:
                    loss = loss_det
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item()
            sched.step()

            va_auc, va_loc = eval_loader(model, va_loader, c_scale)
            score = va_auc - 0.0002 * va_loc
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, 5, 10, 15, 20, 22):
                print(f"Epoch {ep:02d} | Loss={tot_loss/len(tr_loader):.4f} | Val AUC={va_auc:.4f} | Val LocMed={va_loc:.1f}m")

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), ckpt_path)

        te_auc, te_loc = eval_loader(model, te_loader, c_scale)
        print(f"\n[Held-Out Synthetic Test (44 unseen-pipe scenarios)] AUC={te_auc:.4f} | Loc Median={te_loc:.1f}m")

    # Calibrate strictly on 2018 H2
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat18 = compute_features_v2(p18_raw, p_nom_df.values.astype(np.float32), A_norm, day_offset_steps=0, static_offset=static_offset)
    p_v2_18, _ = predict_full_series(model, feat18)
    ps18 = pd.Series(p_v2_18, index=p18.index)

    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    ps18_h2 = ps18[ps18.index >= "2018-07-01"]
    best_cfg, best_f1 = (0.55, 12), -1.0
    for thr in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        for consec in [6, 12, 18]:
            al = extract_alarms(ps18_h2, thr, consec=consec)
            res = evaluate_alarms(al, leaks_18_h2, match_days=7, n_random_trials=1, index_range=ps18_h2.index)
            if res["f1"] > best_f1:
                best_f1 = res["f1"]
                best_cfg = (thr, consec)

    thr_opt, consec_opt = best_cfg
    print(f"[2018 H2 Calibration] Best thr={thr_opt}, consec={consec_opt} -> 2018 H2 F1={best_f1*100:.1f}%")

    # Single-shot test on 2019
    feat19 = compute_features_v2(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), A_norm, day_offset_steps=288, static_offset=static_offset)
    p_v2_19, xy_v2_19 = predict_full_series(model, feat19)
    ps19 = pd.Series(p_v2_19, index=p19.index)
    alarms_19 = extract_alarms(ps19, thr_opt, consec=consec_opt)
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()

    print("\n=== SINGLE-SHOT HELD-OUT 2019 RESULTS (MultiScaleSTGCN_V2) ===")
    for md, label in [(0.25, "6h"), (1, "24h"), (7, "7d")]:
        r = evaluate_alarms(alarms_19, leaks_19, match_days=md, n_random_trials=200, index_range=ps19.index)
        print(f"  {label:>3s} | F1={r['f1']*100:5.1f}% | Rec={r['recall']*100:5.1f}% | Prec={r['precision']*100:5.1f}% | TP={r['tp']}/19 | FP={r['fp']} | RandF1={r['rand_f1']*100:4.1f}%")

    # Localization @6h and @24h on 2019 leaks
    loc_6h, loc_24h = [], []
    rows = []
    for _, lrow in leaks_19.iterrows():
        pid = lrow["linkID"]
        if pid not in pipe_coords:
            continue
        true_xy = pipe_coords[pid]
        t6 = min(p19.index[-1], lrow["startTime"] + pd.Timedelta(hours=6))
        t24 = min(p19.index[-1], lrow["startTime"] + pd.Timedelta(hours=24))
        i6 = p19.index.get_indexer([t6], method="nearest")[0]
        i24 = p19.index.get_indexer([t24], method="nearest")[0]
        pred6 = xy_v2_19[i6] * c_scale + c_min
        pred24 = xy_v2_19[i24] * c_scale + c_min
        d6 = float(np.linalg.norm(pred6 - true_xy))
        d24 = float(np.linalg.norm(pred24 - true_xy))
        loc_6h.append(d6)
        loc_24h.append(d24)
        rows.append({"pipe": pid, "type": lrow["leakType"], "err_6h_m": d6, "err_24h_m": d24})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "v2_stgcn_2019_report.csv"), index=False)
    print(f"  Loc @6h  -> Median={np.median(loc_6h):.1f}m, Mean={np.mean(loc_6h):.1f}m")
    print(f"  Loc @24h -> Median={np.median(loc_24h):.1f}m, Mean={np.mean(loc_24h):.1f}m")


if __name__ == "__main__":
    main()
