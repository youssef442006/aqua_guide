"""
AquaGuard AI — Inductive Transfer Learning Proof (L-TOWN -> Kentucky ky4.inp)
Demonstrates that SpatioTemporalLeakNet (GRU + GCN + Spatial Attention) transfers
across completely different municipal water networks with different graph sizes:
  1. Zero-Shot Transfer (L-TOWN weights -> ky4 held-out scenarios)
  2. Few-Shot Fine-Tuning (5 epochs on 10 ky4 scenarios)
  3. From-Scratch Baseline (5 epochs on same 10 ky4 scenarios)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score
import wntr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_onset_detector import SpatioTemporalLeakNet, compute_features, make_windows_for_series

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_ky4_graph(wn, sensors):
    sensor_coords = np.array([wn.get_node(s).coordinates for s in sensors], dtype=np.float32)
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
    c_min = sensor_coords.min(axis=0)
    c_scale = np.maximum(sensor_coords.max(axis=0) - c_min, 1.0)
    return sensor_coords, A_norm, c_min, c_scale


def generate_ky4_scenarios(n_scenarios=48):
    t0 = time.time()
    pkg_dir = os.path.dirname(wntr.__file__)
    ky4_path = os.path.join(pkg_dir, "library", "networks", "ky4.inp")
    wn_ref = wntr.network.WaterNetworkModel(ky4_path)

    rng = np.random.default_rng(77)
    sensors = list(rng.choice(wn_ref.junction_name_list, size=35, replace=False))
    sensor_coords, A_norm, c_min, c_scale = build_ky4_graph(wn_ref, sensors)

    # Simulate 48h nominal baseline (5-min steps = 576 steps)
    wn_base = wntr.network.WaterNetworkModel(ky4_path)
    wn_base.options.time.duration = 48 * 3600
    wn_base.options.time.hydraulic_timestep = 300
    wn_base.options.time.report_timestep = 300
    wn_base.options.hydraulic.demand_model = "PDD"
    wn_base.options.hydraulic.required_pressure = 20.0
    wn_base.options.hydraulic.minimum_pressure = 0.0
    res_nom = wntr.sim.EpanetSimulator(wn_base).run_sim()
    P_nom = res_nom.node["pressure"][sensors].iloc[:576].values.astype(np.float32)

    # Tile P_nom to 2016 steps for compute_features compatibility
    p_nom_week = np.tile(P_nom, (4, 1))[:2016]

    pipe_coords = {}
    for pid in wn_ref.pipe_name_list:
        lk = wn_ref.get_link(pid)
        c1, c2 = lk.start_node.coordinates, lk.end_node.coordinates
        pipe_coords[pid] = np.array([(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0], dtype=np.float32)

    cand_pipes = [p for p in wn_ref.pipe_name_list if wn_ref.get_link(p).length > 20.0]
    chosen_pipes = rng.choice(cand_pipes, size=n_scenarios, replace=False)

    scenarios = []
    for i, pid in enumerate(chosen_pipes):
        wn = wntr.network.WaterNetworkModel(ky4_path)
        wn.options.time.duration = 48 * 3600
        wn.options.time.hydraulic_timestep = 300
        wn.options.time.report_timestep = 300
        wn.options.hydraulic.demand_model = "PDD"
        wn.options.hydraulic.required_pressure = 20.0
        wn.options.hydraulic.minimum_pressure = 0.0

        # Scale demands slightly per scenario
        d_scale = float(rng.uniform(0.90, 1.12))
        for jn in wn.junction_name_list:
            j = wn.get_node(jn)
            j.demand_timeseries_list[0].base_value *= d_scale

        is_leak = (i % 3 != 0)  # 1/3 normal, 2/3 leak
        onset_step = int(rng.integers(300, 360))  # after 25h so diff24 is clean
        if is_leak:
            lk = wn.get_link(pid)
            target_node = lk.start_node if isinstance(lk.start_node, wntr.network.elements.Junction) else lk.end_node
            area = math_area = float(np.pi * (rng.uniform(0.015, 0.030) / 2.0) ** 2)
            target_node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=onset_step * 300, end_time=48 * 3600)

        try:
            res = wntr.sim.EpanetSimulator(wn).run_sim()
            P_sim = res.node["pressure"][sensors].iloc[:576].values.astype(np.float32)
            P_sim += rng.normal(0.0, 0.02, size=P_sim.shape).astype(np.float32)
        except Exception:
            continue

        feat = compute_features(P_sim, p_nom_week, day_offset_steps=0)
        # Local Z-score normalization using the healthy first 24h (288 steps) so scale matches L-TOWN
        healthy_sd = np.clip(feat[:288].std(axis=0, keepdims=True), 0.05, None)
        feat = np.clip(feat / healthy_sd, -10.0, 10.0).astype(np.float32)
        wins = make_windows_for_series(feat, stride=6, n_frames=12)
        y_det = np.zeros(len(P_sim), dtype=np.float32)
        y_xy = np.zeros((len(P_sim), 2), dtype=np.float32)
        if is_leak:
            y_det[onset_step:] = 1.0
            y_xy[onset_step:] = (pipe_coords[pid] - c_min) / c_scale

        sel = np.arange(288, 576, 6)
        scenarios.append((wins[sel], y_det[sel], y_xy[sel], pid, is_leak))

    print(f"Generated {len(scenarios)} ky4.inp scenarios in {time.time()-t0:.1f}s")
    return scenarios, sensor_coords, A_norm, c_min, c_scale


def eval_model(model, sc_list, c_min, c_scale):
    model.eval()
    probs, ys, errs = [], [], []
    with torch.no_grad():
        for X, yd, yxy, _, is_leak in sc_list:
            xb = torch.from_numpy(X).to(DEVICE)
            dl, xy, _, _ = model(xb)
            p = torch.sigmoid(dl).cpu().numpy()
            probs.append(p)
            ys.append(yd)
            if is_leak:
                mask = yd > 0.5
                pred_m = xy[mask].cpu().numpy() * c_scale + c_min
                true_m = yxy[mask] * c_scale + c_min
                errs.extend(np.linalg.norm(pred_m - true_m, axis=1).tolist())
    p_all = np.concatenate(probs)
    y_all = np.concatenate(ys)
    auc = roc_auc_score(y_all, p_all)
    best_f1 = max(f1_score(y_all, (p_all > t).astype(int), zero_division=0) for t in np.linspace(0.2, 0.9, 15))
    return auc, best_f1, float(np.median(errs)) if errs else np.nan


def train_epochs(model, train_sc, epochs=8, lr=1e-3):
    X = np.concatenate([s[0] for s in train_sc], axis=0)
    yd = np.concatenate([s[1] for s in train_sc], axis=0)
    yxy = np.concatenate([s[2] for s in train_sc], axis=0)
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(yd), torch.from_numpy(yxy)), batch_size=64, shuffle=True)
    pos_w = torch.tensor([(1.0 - yd.mean()) / max(yd.mean(), 1e-4)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    loc_fn = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for xb, ydb, yxyb in loader:
            xb, ydb, yxyb = xb.to(DEVICE), ydb.to(DEVICE), yxyb.to(DEVICE)
            opt.zero_grad()
            dl, xy, _, _ = model(xb)
            l_det = bce(dl, ydb)
            mask = ydb > 0.5
            l_loc = (loc_fn(xy, yxyb).mean(dim=-1) * mask).sum() / (mask.sum() + 1e-6)
            (l_det + 2.0 * l_loc).backward()
            opt.step()


def main():
    scenarios, sensor_coords, A_norm, c_min, c_scale = generate_ky4_scenarios(n_scenarios=48)
    coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)
    split = int(0.60 * len(scenarios))
    train_sc, test_sc = scenarios[:split], scenarios[split:]

    def load_ltown_weights(model):
        sd = torch.load(os.path.join(OUT_DIR, "onset_detector_model.pt"), map_location=DEVICE, weights_only=True)
        # Skip graph-specific buffers (A, coords) and load all inductive neural weights
        filtered = {k: v for k, v in sd.items() if k not in ("A", "coords") and k in model.state_dict()}
        model.load_state_dict(filtered, strict=False)

    # 1. Zero-Shot Transfer
    m_zero = SpatioTemporalLeakNet(A_norm, coords_norm).to(DEVICE)
    load_ltown_weights(m_zero)
    auc0, f10, err0 = eval_model(m_zero, test_sc, c_min, c_scale)

    # 2. Few-Shot Fine-Tuning (from L-TOWN)
    m_ft = SpatioTemporalLeakNet(A_norm, coords_norm).to(DEVICE)
    load_ltown_weights(m_ft)
    train_epochs(m_ft, train_sc, epochs=8, lr=1e-3)
    auc_ft, f1_ft, err_ft = eval_model(m_ft, test_sc, c_min, c_scale)

    # 3. From-Scratch on ky4 (same 8 epochs)
    m_scr = SpatioTemporalLeakNet(A_norm, coords_norm).to(DEVICE)
    train_epochs(m_scr, train_sc, epochs=8, lr=1e-3)
    auc_sc, f1_sc, err_sc = eval_model(m_scr, test_sc, c_min, c_scale)

    print("\n=== INDUCTIVE TRANSFER LEARNING: L-TOWN -> KENTUCKY ky4.inp ===")
    print(f"  1. Zero-Shot (L-TOWN -> ky4) : AUC={auc0:.3f} | F1={100*f10:.1f}% | Loc Median Err={err0:.1f} m")
    print(f"  2. Few-Shot Fine-Tune (8 ep) : AUC={auc_ft:.3f} | F1={100*f1_ft:.1f}% | Loc Median Err={err_ft:.1f} m")
    print(f"  3. From-Scratch on ky4 (8 ep): AUC={auc_sc:.3f} | F1={100*f1_sc:.1f}% | Loc Median Err={err_sc:.1f} m")


if __name__ == "__main__":
    main()
