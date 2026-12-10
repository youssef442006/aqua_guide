"""
AquaGuard AI — Unseen 3rd Municipal Network Test: ky10.inp (1043 pipes, 13 tanks, 13 pumps)
Tests our saved Generalizable ST-GCN (trained ONLY on L-TOWN + ky4.inp) on a brand-new unseen city:
  1. Zero-Shot Transfer (0 training on ky10)
  2. Few-Shot Fine-Tuning (8 epochs on 12 ky10 scenarios -> held-out test on 12)
  3. From-Scratch Baseline (8 epochs on same 12 ky10 scenarios)
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score
import wntr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_onset_detector import compute_features, make_windows_for_series
from train_generalizable_stgcn import GeneralizableSTGCN, extract_graph_and_physics, z_normalize_features

SEED = 123
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_ky10_scenarios(n_scenarios=24):
    t0 = time.time()
    pkg_dir = os.path.dirname(wntr.__file__)
    ky10_path = os.path.join(pkg_dir, "library", "networks", "ky10.inp")
    wn_ref = wntr.network.WaterNetworkModel(ky10_path)

    rng = np.random.default_rng(123)
    sensors = list(rng.choice(wn_ref.junction_name_list, size=30, replace=False))
    A_norm, coords_norm, phys, pipe_coords, c_min, c_scale = extract_graph_and_physics(wn_ref, sensors)

    wn_base = wntr.network.WaterNetworkModel(ky10_path)
    wn_base.options.time.duration = 48 * 3600
    wn_base.options.time.hydraulic_timestep = 300
    wn_base.options.time.report_timestep = 300
    wn_base.options.hydraulic.demand_model = "PDD"
    wn_base.options.hydraulic.required_pressure = 20.0
    wn_base.options.hydraulic.minimum_pressure = 0.0
    res_nom = wntr.sim.EpanetSimulator(wn_base).run_sim()
    P_nom = res_nom.node["pressure"][sensors].iloc[:576].values.astype(np.float32)
    p_nom_week = np.tile(P_nom, (4, 1))[:2016]

    cand_pipes = [p for p in wn_ref.pipe_name_list if wn_ref.get_link(p).length > 20.0]
    chosen = rng.choice(cand_pipes, size=n_scenarios, replace=False)

    scenarios = []
    for i, pid in enumerate(chosen):
        wn = wntr.network.WaterNetworkModel(ky10_path)
        wn.options.time.duration = 48 * 3600
        wn.options.time.hydraulic_timestep = 300
        wn.options.time.report_timestep = 300
        wn.options.hydraulic.demand_model = "PDD"
        wn.options.hydraulic.required_pressure = 20.0
        wn.options.hydraulic.minimum_pressure = 0.0

        d_scale = float(rng.uniform(0.90, 1.12))
        for jn in wn.junction_name_list:
            wn.get_node(jn).demand_timeseries_list[0].base_value *= d_scale

        is_leak = (i % 3 != 0)
        onset_step = int(rng.integers(300, 360))
        if is_leak:
            lk = wn.get_link(pid)
            node = lk.start_node if isinstance(lk.start_node, wntr.network.elements.Junction) else lk.end_node
            area = float(np.pi * (rng.uniform(0.015, 0.030) / 2.0) ** 2)
            node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=onset_step * 300, end_time=48 * 3600)

        try:
            res = wntr.sim.EpanetSimulator(wn).run_sim()
            P_sim = res.node["pressure"][sensors].iloc[:576].values.astype(np.float32)
            P_sim += rng.normal(0.0, 0.02, size=P_sim.shape).astype(np.float32)
        except Exception:
            continue

        feat = z_normalize_features(compute_features(P_sim, p_nom_week, day_offset_steps=0), healthy_steps=288)
        wins = make_windows_for_series(feat, stride=6, n_frames=12)
        y_det = np.zeros(len(P_sim), dtype=np.float32)
        y_xy = np.zeros((len(P_sim), 2), dtype=np.float32)
        if is_leak:
            y_det[onset_step:] = 1.0
            y_xy[onset_step:] = (pipe_coords[pid] - c_min) / c_scale
        sel = np.arange(288, 576, 6)
        scenarios.append((wins[sel], y_det[sel], y_xy[sel], pid, is_leak))

    print(f"Generated {len(scenarios)} ky10.inp scenarios in {time.time()-t0:.1f}s")
    return scenarios, A_norm, coords_norm, phys, c_min, c_scale


def eval_net(model, sc_list, A_t, c_t, p_t, c_min, c_scale):
    model.eval()
    probs, ys, errs = [], [], []
    with torch.no_grad():
        for X, yd, yxy, _, is_leak in sc_list:
            dl, xy = model(torch.from_numpy(X).to(DEVICE), A_t, c_t, p_t)
            probs.append(torch.sigmoid(dl).cpu().numpy())
            ys.append(yd)
            if is_leak:
                m = yd > 0.5
                errs.extend(np.linalg.norm(xy[m].cpu().numpy() * c_scale + c_min - (yxy[m] * c_scale + c_min), axis=1).tolist())
    p_all, y_all = np.concatenate(probs), np.concatenate(ys)
    auc = roc_auc_score(y_all, p_all)
    best_f1 = max(f1_score(y_all, (p_all > t).astype(int), zero_division=0) for t in np.linspace(0.2, 0.9, 15))
    return auc, best_f1, float(np.median(errs)) if errs else np.nan


def train_net(model, train_sc, A_t, c_t, p_t, epochs=8, lr=1e-3):
    X = np.concatenate([s[0] for s in train_sc], axis=0)
    yd = np.concatenate([s[1] for s in train_sc], axis=0)
    yxy = np.concatenate([s[2] for s in train_sc], axis=0)
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(yd), torch.from_numpy(yxy)), batch_size=64, shuffle=True)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1.0 - yd.mean()) / max(yd.mean(), 1e-4)], device=DEVICE))
    loc_fn = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for xb, ydb, yxyb in loader:
            xb, ydb, yxyb = xb.to(DEVICE), ydb.to(DEVICE), yxyb.to(DEVICE)
            opt.zero_grad()
            dl, xy = model(xb, A_t, c_t, p_t)
            m = ydb > 0.5
            loss = bce(dl, ydb) + 2.0 * (loc_fn(xy, yxyb).mean(dim=-1) * m).sum() / (m.sum() + 1e-6)
            loss.backward()
            opt.step()


def main():
    scenarios, A_norm, coords_norm, phys, c_min, c_scale = generate_ky10_scenarios(n_scenarios=24)
    A_t = torch.tensor(A_norm, device=DEVICE)
    c_t = torch.tensor(coords_norm, device=DEVICE)
    p_t = torch.tensor(phys, device=DEVICE)
    split = len(scenarios) // 2
    train_sc, test_sc = scenarios[:split], scenarios[split:]

    ckpt = os.path.join(OUT_DIR, "generalizable_stgcn_model.pt")

    m_zero = GeneralizableSTGCN(attn_temp=0.25).to(DEVICE)
    m_zero.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    auc0, f10, err0 = eval_net(m_zero, test_sc, A_t, c_t, p_t, c_min, c_scale)

    m_ft = GeneralizableSTGCN(attn_temp=0.25).to(DEVICE)
    m_ft.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    train_net(m_ft, train_sc, A_t, c_t, p_t, epochs=8, lr=1e-3)
    auc_ft, f1_ft, err_ft = eval_net(m_ft, test_sc, A_t, c_t, p_t, c_min, c_scale)

    m_scr = GeneralizableSTGCN(attn_temp=0.25).to(DEVICE)
    train_net(m_scr, train_sc, A_t, c_t, p_t, epochs=8, lr=1e-3)
    auc_sc, f1_sc, err_sc = eval_net(m_scr, test_sc, A_t, c_t, p_t, c_min, c_scale)

    print("\n=== UNSEEN 3RD CITY TEST: KENTUCKY ky10.inp (1043 pipes, 13 tanks, 13 pumps) ===")
    print(f"  1. Zero-Shot (L-TOWN+ky4 -> ky10) : AUC={auc0:.3f} | F1={100*f10:.1f}% | Loc Median={err0:.1f} m")
    print(f"  2. Few-Shot Fine-Tune (8 ep)      : AUC={auc_ft:.3f} | F1={100*f1_ft:.1f}% | Loc Median={err_ft:.1f} m")
    print(f"  3. From-Scratch on ky10 (8 ep)    : AUC={auc_sc:.3f} | F1={100*f1_sc:.1f}% | Loc Median={err_sc:.1f} m")


if __name__ == "__main__":
    main()
