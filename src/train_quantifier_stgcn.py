"""
AquaGuard AI — Multi-Task ST-GCN with Leak Rate Quantification (m3/h)
3 Output Heads:
  1. Detection (Onset probability)
  2. Localization (x, y coordinates)
  3. Quantification (Estimated new leak rate in m3/h via Softplus regression)
Evaluates MAE, RMSE, and R2 on BOTH realistic_v2 held-out test split and 2019 real leaks.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_absolute_error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info
from train_onset_detector import build_network_info, compute_features, make_windows_for_series

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
AUG_DIR = os.path.join(BASE_DIR, "augmentation", "outputs", "realistic_v2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QuantifierDataset(Dataset):
    def __init__(self, split, manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False):
        self.Xs, self.yds, self.yxys, self.yrates = [], [], [], []
        self.add_noise = add_noise
        p_cols = [f"P_{c}" for c in p_nom_df.columns]
        p_nom_arr = p_nom_df.values.astype(np.float32)
        sub = manifest_df[manifest_df["split"] == split]

        for _, row in sub.iterrows():
            sid = row["scenario_id"]
            df = pd.read_parquet(os.path.join(AUG_DIR, "timeseries", f"{sid}.parquet"))
            day_off = pd.Timestamp(df["timestamp"].iloc[0]).weekday() * 288
            feat = compute_features(df[p_cols].values.astype(np.float32), p_nom_arr, day_offset_steps=day_off)

            y_det = np.zeros(len(df), dtype=np.float32)
            y_xy = np.zeros((len(df), 2), dtype=np.float32)
            y_rate = np.zeros(len(df), dtype=np.float32)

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
                    # Sum active onset leak rates per timestep; pick dominant pipe for xy
                    rate_sum = ldf_onset.groupby("timestamp")["leak_rate_m3h"].sum().to_dict()
                    dom = ldf_onset.sort_values("leak_rate_m3h", ascending=False).drop_duplicates("timestamp")
                    ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
                    for _, lrow in dom.iterrows():
                        ti = ts_to_idx.get(lrow["timestamp"])
                        pid = lrow["leak_pipe_id"]
                        if ti is not None and pid in pipe_coords:
                            y_det[ti] = 1.0
                            y_xy[ti] = (pipe_coords[pid] - c_min) / c_scale
                            y_rate[ti] = float(rate_sum.get(lrow["timestamp"], lrow["leak_rate_m3h"]))

            wins = make_windows_for_series(feat, stride=6, n_frames=12)
            sel = np.arange(288, len(df), sample_step)
            self.Xs.append(wins[sel])
            self.yds.append(y_det[sel])
            self.yxys.append(y_xy[sel])
            self.yrates.append(y_rate[sel])

        self.X = np.concatenate(self.Xs, axis=0)
        self.y_det = np.concatenate(self.yds, axis=0)
        self.y_xy = np.concatenate(self.yxys, axis=0)
        self.y_rate = np.concatenate(self.yrates, axis=0)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        if self.add_noise:
            S = x.shape[1]
            x += np.random.normal(0.0, 0.05, size=(1, S, 1)).astype(np.float32)
            x[:, :, 1:] += np.random.normal(0.0, 0.05, size=(1, 1, 1)).astype(np.float32)
            x *= np.random.uniform(0.85, 1.15, size=(1, S, 1)).astype(np.float32)
            x += np.random.normal(0.0, 0.04, size=x.shape).astype(np.float32)
        return (
            torch.from_numpy(x),
            torch.tensor(self.y_det[idx], dtype=torch.float32),
            torch.from_numpy(self.y_xy[idx]),
            torch.tensor(self.y_rate[idx], dtype=torch.float32),
        )


class QuantifierSTGCN(nn.Module):
    def __init__(self, A_norm, sensor_coords_norm):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_norm, dtype=torch.float32))
        self.register_buffer("coords", torch.tensor(sensor_coords_norm, dtype=torch.float32))

        self.gru = nn.GRU(input_size=2, hidden_size=32, num_layers=1, batch_first=True)
        self.gcn1 = nn.Linear(32, 32)
        self.gcn2 = nn.Linear(32, 32)
        self.norm1 = nn.LayerNorm(32)
        self.norm2 = nn.LayerNorm(32)

        self.det_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
        self.loc_attn = nn.Sequential(nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1))
        self.rate_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Softplus(),
        )

    def forward(self, x):
        B, T, S, C = x.shape
        _, h_n = self.gru(x.permute(0, 2, 1, 3).reshape(B * S, T, C))
        h = h_n.squeeze(0).reshape(B, S, 32)
        h = h + torch.relu(self.norm1(self.gcn1(torch.matmul(self.A, h))))
        h = h + torch.relu(self.norm2(self.gcn2(torch.matmul(self.A, h))))

        h_glob = torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=-1)
        det_logit = self.det_head(h_glob).squeeze(-1)
        attn_w = torch.softmax(self.loc_attn(h).squeeze(-1) / 0.25, dim=-1)
        xy_norm = torch.matmul(attn_w, self.coords)
        rate_m3h = self.rate_head(h_glob).squeeze(-1)
        return det_logit, xy_norm, rate_m3h


def main():
    print(f"Device: {DEVICE} | Multi-Task ST-GCN + Leak Quantification (m3/h)")
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sensor_coords, A_norm, pipe_coords, c_min, c_scale, _, _ = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)
    manifest_df = pd.read_csv(os.path.join(AUG_DIR, "split_manifest.csv"))

    train_ds = QuantifierDataset("train", manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=True)
    val_ds = QuantifierDataset("val", manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False)
    print(f"Samples -> Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = QuantifierSTGCN(A_norm, sensor_coords_norm).to(DEVICE)
    pos_w = torch.tensor([(1.0 - train_ds.y_det.mean()) / max(train_ds.y_det.mean(), 1e-4)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    huber = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best_val, best_state = float("inf"), None
    for epoch in range(1, 16):
        model.train()
        for xb, yd, yxy, yr in train_loader:
            xb, yd, yxy, yr = xb.to(DEVICE), yd.to(DEVICE), yxy.to(DEVICE), yr.to(DEVICE)
            opt.zero_grad()
            dl, xy, pr = model(xb)
            m = yd > 0.5
            l_det = bce(dl, yd)
            l_loc = (huber(xy, yxy).mean(dim=-1) * m).sum() / (m.sum() + 1e-6)
            l_rate = (huber(pr, yr) * m).sum() / (m.sum() + 1e-6)
            (l_det + 2.0 * l_loc + 0.15 * l_rate).backward()
            opt.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yd, yxy, yr in val_loader:
                xb, yd, yxy, yr = xb.to(DEVICE), yd.to(DEVICE), yxy.to(DEVICE), yr.to(DEVICE)
                dl, xy, pr = model(xb)
                m = yd > 0.5
                l_det = bce(dl, yd)
                l_loc = (huber(xy, yxy).mean(dim=-1) * m).sum() / (m.sum() + 1e-6)
                l_rate = (huber(pr, yr) * m).sum() / (m.sum() + 1e-6)
                va_loss += (l_det + 2.0 * l_loc + 0.15 * l_rate).item() * len(xb)
        va_loss /= len(val_ds)
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d}/15 | Val Loss={va_loss:.4f}")

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT_DIR, "quantifier_stgcn_model.pt"))
    del train_ds, val_ds, train_loader, val_loader

    # 1. Evaluate Quantification on Sim-Test (held-out pipes)
    test_ds = QuantifierDataset("test", manifest_df, p_nom_df, pipe_coords, c_min, c_scale, sample_step=12, add_noise=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    model.eval()
    preds_s, trues_s = [], []
    with torch.no_grad():
        for xb, yd, _, yr in test_loader:
            _, _, pr = model(xb.to(DEVICE))
            m = yd.numpy() > 0.5
            if m.any():
                preds_s.append(pr.cpu().numpy()[m])
                trues_s.append(yr.numpy()[m])
    ps, ts = np.concatenate(preds_s), np.concatenate(trues_s)
    print(f"\n=== 1. SIM-TEST QUANTIFICATION (Held-out pipes, active leaks) ===")
    print(f"  MAE={mean_absolute_error(ts, ps):.2f} m3/h | R2={r2_score(ts, ps):.3f} | Mean True={ts.mean():.2f}, Mean Pred={ps.mean():.2f}")

    # 2. Evaluate Quantification on REAL 2019 Leaks (at +24h for abrupt, +7d for incipient, and peakTime)
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    l19_flow = pd.read_csv(os.path.join(DATA_DIR, "2019_Leakages.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    static_offset = np.median(pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True), axis=0, keepdims=True).astype(np.float32)
    feat19 = compute_features(p19[p_nom_df.columns].values.astype(np.float32), p_nom_df.values.astype(np.float32), day_offset_steps=288, static_offset=static_offset)
    wins19 = make_windows_for_series(feat19, stride=6, n_frames=12)

    pred_rates = []
    with torch.no_grad():
        for i in range(0, len(wins19), 512):
            _, _, pr = model(torch.from_numpy(wins19[i : i + 512]).to(DEVICE))
            pred_rates.append(pr.cpu().numpy())
    pr19 = np.concatenate(pred_rates)

    true_q, pred_q = [], []
    print("\n=== 2. REAL 2019 LEAK QUANTIFICATION (at +24h abrupt / +7d incipient) ===")
    for _, row in leaks_19.iterrows():
        pid = row["linkID"]
        offset_h = 24 if row["leakType"] == "abrupt" else 168
        t_eval = min(row["startTime"] + pd.Timedelta(hours=offset_h), row["endTime"])
        ti = p19.index.get_indexer([t_eval], method="nearest")[0]
        tq = float(l19_flow[pid].iloc[ti]) if pid in l19_flow.columns else 0.0
        pq = float(pr19[ti])
        true_q.append(tq)
        pred_q.append(pq)
        print(f"  {pid:>4} ({row['leakType'][:5]:>5}) | True={tq:5.2f} m3/h | Pred={pq:5.2f} m3/h | Err={abs(pq-tq):5.2f}")

    print(f"\n  Real 2019 MAE={mean_absolute_error(true_q, pred_q):.2f} m3/h | R2={r2_score(true_q, pred_q):.3f}")


if __name__ == "__main__":
    main()
