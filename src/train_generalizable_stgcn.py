"""
AquaGuard AI — Generalizable Physics-Aware ST-GCN (Multi-Network)
100% network-agnostic architecture:
  - Dynamic features: Local Z-score normalized (diff24, diff7d) per sensor
  - Static physical node features: [norm_diameter, norm_length, norm_degree]
  - Sharp Spatial Attention (T=0.25) to prevent averaging across distant zones
  - Joint Multi-Network Training on L-TOWN (S=33) + Kentucky ky4.inp (S=35)
  - Hold-out test on BOTH L-TOWN 2019 real SCADA (single-shot unverified)
    and ky4.inp held-out scenarios
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score
import wntr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms
from train_onset_detector import compute_features, make_windows_for_series, extract_alarms, wilson_ci
from inductive_transfer_ky4 import generate_ky4_scenarios

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
AUG_DIR = os.path.join(BASE_DIR, "augmentation", "outputs", "realistic_v2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_graph_and_physics(wn, sensor_nodes):
    """Extract normalized adjacency A_norm, sensor coords, and static physical node features (S, 3)."""
    sensor_coords = np.array([wn.get_node(n).coordinates for n in sensor_nodes], dtype=np.float32)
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

    # Static physical node features: [log_diam, log_len, degree]
    node_phys = []
    for n in sensor_nodes:
        links = wn.get_links_for_node(n)
        diams = [wn.get_link(lid).diameter * 1000.0 for lid in links if hasattr(wn.get_link(lid), "diameter")]
        lens = [wn.get_link(lid).length for lid in links if hasattr(wn.get_link(lid), "length")]
        avg_d = np.mean(diams) if diams else 100.0
        avg_l = np.mean(lens) if lens else 50.0
        deg = len(links)
        node_phys.append([np.log1p(avg_d) / 6.0, np.log1p(avg_l) / 7.0, deg / 4.0])
    node_phys = np.array(node_phys, dtype=np.float32)  # (S, 3)

    c_min = sensor_coords.min(axis=0)
    c_scale = np.maximum(sensor_coords.max(axis=0) - c_min, 1.0)
    coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    pipe_coords = {}
    for pid in wn.pipe_name_list:
        lk = wn.get_link(pid)
        c1, c2 = lk.start_node.coordinates, lk.end_node.coordinates
        pipe_coords[pid] = np.array([(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0], dtype=np.float32)

    return A_norm, coords_norm, node_phys, pipe_coords, c_min, c_scale


def z_normalize_features(feat, healthy_steps=288):
    """Scale-invariant per-sensor Z-score using only local healthy baseline."""
    sd = np.clip(feat[:healthy_steps].std(axis=0, keepdims=True), 0.04, None)
    return np.clip(feat / sd, -10.0, 10.0).astype(np.float32)


class LTownZDataset(Dataset):
    def __init__(self, split, manifest_df, p_nom_df, pipe_coords, c_min, c_scale, max_scenarios=100, sample_step=12):
        Xs, yds, yxys = [], [], []
        p_cols = [f"P_{c}" for c in p_nom_df.columns]
        p_nom_arr = p_nom_df.values.astype(np.float32)
        sub = manifest_df[manifest_df["split"] == split].iloc[:max_scenarios]

        for _, row in sub.iterrows():
            sid = row["scenario_id"]
            df = pd.read_parquet(os.path.join(AUG_DIR, "timeseries", f"{sid}.parquet"))
            day_off = pd.Timestamp(df["timestamp"].iloc[0]).weekday() * 288
            feat = compute_features(df[p_cols].values.astype(np.float32), p_nom_arr, day_offset_steps=day_off)
            feat = z_normalize_features(feat, healthy_steps=288)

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
                    dom = ldf_act[(age_h >= 0) & (age_h <= 72.0)].sort_values("leak_rate_m3h", ascending=False).drop_duplicates("timestamp")
                    ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
                    for _, lr in dom.iterrows():
                        ti = ts_to_idx.get(lr["timestamp"])
                        pid = lr["leak_pipe_id"]
                        if ti is not None and pid in pipe_coords:
                            y_det[ti] = 1.0
                            y_xy[ti] = (pipe_coords[pid] - c_min) / c_scale

            wins = make_windows_for_series(feat, stride=6, n_frames=12)
            sel = np.arange(288, len(df), sample_step)
            Xs.append(wins[sel])
            yds.append(y_det[sel])
            yxys.append(y_xy[sel])

        self.X = np.concatenate(Xs, axis=0)
        self.yd = np.concatenate(yds, axis=0)
        self.yxy = np.concatenate(yxys, axis=0)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.yd[idx]), torch.from_numpy(self.yxy[idx])


class GeneralizableSTGCN(nn.Module):
    def __init__(self, attn_temp=0.25):
        super().__init__()
        self.attn_temp = attn_temp
        self.gru = nn.GRU(input_size=2, hidden_size=32, num_layers=1, batch_first=True)
        self.phys_proj = nn.Linear(3, 16)
        self.gcn1 = nn.Linear(48, 48)
        self.gcn2 = nn.Linear(48, 48)
        self.norm1 = nn.LayerNorm(48)
        self.norm2 = nn.LayerNorm(48)

        self.det_head = nn.Sequential(
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )
        self.loc_attn = nn.Sequential(
            nn.Linear(48, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
        )

    def forward(self, x, A_norm, coords_norm, node_phys):
        # x: (B, T=12, S, 2), A_norm: (S, S), coords_norm: (S, 2), node_phys: (S, 3)
        B, T, S, C = x.shape
        _, h_n = self.gru(x.permute(0, 2, 1, 3).reshape(B * S, T, C))
        h_dyn = h_n.squeeze(0).reshape(B, S, 32)
        h_phys = torch.relu(self.phys_proj(node_phys)).unsqueeze(0).expand(B, -1, -1)
        h = torch.cat([h_dyn, h_phys], dim=-1)  # (B, S, 48)

        h = h + torch.relu(self.norm1(self.gcn1(torch.matmul(A_norm, h))))
        h = h + torch.relu(self.norm2(self.gcn2(torch.matmul(A_norm, h))))

        h_global = torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=-1)
        det_logit = self.det_head(h_global).squeeze(-1)

        # Sharp Spatial Attention (T=0.25) -> prevents cross-city averaging
        attn_logits = self.loc_attn(h).squeeze(-1) / self.attn_temp
        attn_w = torch.softmax(attn_logits, dim=-1)
        xy_norm = torch.matmul(attn_w, coords_norm)
        return det_logit, xy_norm


def predict_series(model, feat, A_t, coords_t, phys_t, batch_size=512):
    wins = make_windows_for_series(feat, stride=6, n_frames=12)
    probs, xys = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(wins), batch_size):
            xb = torch.from_numpy(wins[i : i + batch_size]).to(DEVICE)
            dl, xy = model(xb, A_t, coords_t, phys_t)
            probs.append(torch.sigmoid(dl).cpu().numpy())
            xys.append(xy.cpu().numpy())
    return np.concatenate(probs), np.concatenate(xys)


def main():
    print(f"Device: {DEVICE} | Multi-Network Generalizable ST-GCN")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    wn_lt = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    A_lt, coords_lt, phys_lt, pipe_coords_lt, c_min_lt, c_scale_lt = extract_graph_and_physics(wn_lt, p_nom_df.columns)

    manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))
    lt_train = LTownZDataset("train", manifest_df, p_nom_df, pipe_coords_lt, c_min_lt, c_scale_lt, max_scenarios=90, sample_step=12)
    lt_val = LTownZDataset("val", manifest_df, p_nom_df, pipe_coords_lt, c_min_lt, c_scale_lt, max_scenarios=30, sample_step=12)

    # Generate ky4.inp scenarios (48 scenarios: 30 train, 18 held-out)
    ky_sc, ky_coords, A_ky, c_min_ky, c_scale_ky = generate_ky4_scenarios(n_scenarios=48)
    pkg_dir = os.path.dirname(wntr.__file__)
    wn_ky = wntr.network.WaterNetworkModel(os.path.join(pkg_dir, "library", "networks", "ky4.inp"))
    rng_ky = np.random.default_rng(77)
    ky_sensors = list(rng_ky.choice(wn_ky.junction_name_list, size=35, replace=False))
    A_ky, coords_ky, phys_ky, _, _, _ = extract_graph_and_physics(wn_ky, ky_sensors)

    ky_train_sc, ky_test_sc = ky_sc[:30], ky_sc[30:]
    X_ky = np.concatenate([s[0] for s in ky_train_sc], axis=0)
    yd_ky = np.concatenate([s[1] for s in ky_train_sc], axis=0)
    yxy_ky = np.concatenate([s[2] for s in ky_train_sc], axis=0)

    lt_loader = DataLoader(lt_train, batch_size=256, shuffle=True)
    ky_loader = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_ky), torch.from_numpy(yd_ky), torch.from_numpy(yxy_ky)), batch_size=64, shuffle=True)

    A_lt_t, c_lt_t, p_lt_t = torch.tensor(A_lt, device=DEVICE), torch.tensor(coords_lt, device=DEVICE), torch.tensor(phys_lt, device=DEVICE)
    A_ky_t, c_ky_t, p_ky_t = torch.tensor(A_ky, device=DEVICE), torch.tensor(coords_ky, device=DEVICE), torch.tensor(phys_ky, device=DEVICE)

    model = GeneralizableSTGCN(attn_temp=0.25).to(DEVICE)
    bce_lt = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1.0 - lt_train.yd.mean()) / max(lt_train.yd.mean(), 1e-4)], device=DEVICE))
    bce_ky = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1.0 - yd_ky.mean()) / max(yd_ky.mean(), 1e-4)], device=DEVICE))
    loc_fn = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    print(f"Joint Training: L-TOWN ({len(lt_train)} wins) + ky4 ({len(X_ky)} wins)...")
    for epoch in range(1, 16):
        model.train()
        ky_iter = iter(ky_loader)
        tot_loss = 0.0
        for xb, yd, yxy in lt_loader:
            xb, yd, yxy = xb.to(DEVICE), yd.to(DEVICE), yxy.to(DEVICE)
            opt.zero_grad()
            dl, xy = model(xb, A_lt_t, c_lt_t, p_lt_t)
            m = yd > 0.5
            loss = bce_lt(dl, yd) + 2.0 * (loc_fn(xy, yxy).mean(dim=-1) * m).sum() / (m.sum() + 1e-6)

            try:
                xk, ydk, yxyk = next(ky_iter)
            except StopIteration:
                ky_iter = iter(ky_loader)
                xk, ydk, yxyk = next(ky_iter)
            xk, ydk, yxyk = xk.to(DEVICE), ydk.to(DEVICE), yxyk.to(DEVICE)
            dlk, xyk = model(xk, A_ky_t, c_ky_t, p_ky_t)
            mk = ydk > 0.5
            loss_k = bce_ky(dlk, ydk) + 2.0 * (loc_fn(xyk, yxyk).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-6)

            (loss + 0.5 * loss_k).backward()
            opt.step()
            tot_loss += loss.item()
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d}/15 | Joint Loss={tot_loss/len(lt_loader):.4f}")

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "generalizable_stgcn_model.pt"))

    # --- 1. HOLD-OUT TEST ON L-TOWN 2019 (single-shot status unverified) ---
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    static_offset = np.median(pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True), axis=0, keepdims=True).astype(np.float32)

    feat18 = compute_features(p18_raw, p_nom_df.values.astype(np.float32), day_offset_steps=0, static_offset=static_offset)
    feat19 = compute_features(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)
    healthy_sd_lt = np.clip(feat18[:2016].std(axis=0, keepdims=True), 0.04, None)
    feat18 = np.clip(feat18 / healthy_sd_lt, -10.0, 10.0).astype(np.float32)
    feat19 = np.clip(feat19 / healthy_sd_lt, -10.0, 10.0).astype(np.float32)

    prob18, _ = predict_series(model, feat18, A_lt_t, c_lt_t, p_lt_t)
    prob19, xy19_norm = predict_series(model, feat19, A_lt_t, c_lt_t, p_lt_t)

    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    best_thr, best_f1 = 0.85, -1.0
    ps18 = pd.Series(prob18, index=p18.index)
    for thr in [0.70, 0.80, 0.85, 0.90, 0.95]:
        al = extract_alarms(ps18.loc["2018-07-01":], thr, min_consec=12, cooldown_days=5)
        ev = evaluate_alarms(al, leaks_18_h2, match_days=7.0, n_random_trials=20, index_range=p18.loc["2018-07-01":].index)
        if ev["f1"] > best_f1:
            best_f1, best_thr = ev["f1"], thr

    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()
    al_19 = extract_alarms(pd.Series(prob19, index=p19.index), best_thr, min_consec=12, cooldown_days=5)
    print(f"\n=== HOLD-OUT 1: L-TOWN 2019 REAL DATA (thr={best_thr}, 2018 H2 F1={100*best_f1:.1f}%; single-shot unverified) ===")
    for w_lbl, md in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
        ev = evaluate_alarms(al_19, leaks_19, match_days=md, index_range=p19.index)
        ci = wilson_ci(ev["tp"], 19)
        print(f"  Win={w_lbl:>3} | TP={ev['tp']:2d}/19, FP={ev['fp']:2d} | Rec={100*ev['recall']:5.1f}% CI=[{100*ci[0]:.1f}%,{100*ci[1]:.1f}%] | Prec={100*ev['precision']:5.1f}% | F1={100*ev['f1']:5.1f}%")

    xy19_m = xy19_norm * c_scale_lt + c_min_lt
    errs_6h = []
    for _, row in leaks_19.iterrows():
        t_eval = min(row["startTime"] + pd.Timedelta(hours=6), row["endTime"])
        ti = p19.index.get_indexer([t_eval], method="nearest")[0]
        errs_6h.append(float(np.linalg.norm(xy19_m[ti] - pipe_coords_lt[row["linkID"]])))
    print(f"  L-TOWN Localization @6h -> Median: {np.median(errs_6h):.1f} m | Mean: {np.mean(errs_6h):.1f} m")

    # --- 2. HELD-OUT TEST ON KY4.INP ---
    model.eval()
    probs_k, ys_k, errs_k = [], [], []
    with torch.no_grad():
        for Xk, ydk, yxyk, _, is_leak in ky_test_sc:
            dlk, xyk = model(torch.from_numpy(Xk).to(DEVICE), A_ky_t, c_ky_t, p_ky_t)
            probs_k.append(torch.sigmoid(dlk).cpu().numpy())
            ys_k.append(ydk)
            if is_leak:
                m = ydk > 0.5
                errs_k.extend(np.linalg.norm(xyk[m].cpu().numpy() * c_scale_ky + c_min_ky - (yxyk[m] * c_scale_ky + c_min_ky), axis=1).tolist())
    pk, yk = np.concatenate(probs_k), np.concatenate(ys_k)
    auc_k = roc_auc_score(yk, pk)
    f1_k = max(f1_score(yk, (pk > t).astype(int), zero_division=0) for t in np.linspace(0.2, 0.9, 15))
    print(f"\n=== HELD-OUT 2: KENTUCKY ky4.inp (18 held-out scenarios) ===")
    print(f"  ky4 Detection: AUC={auc_k:.3f} | Best F1={100*f1_k:.1f}% | Loc Median={np.median(errs_k):.1f} m")


if __name__ == "__main__":
    main()
