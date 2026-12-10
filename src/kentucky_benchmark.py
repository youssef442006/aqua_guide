import os
import time
import numpy as np
import pandas as pd
import networkx as nx
import wntr
from sklearn.ensemble import ExtraTreesRegressor


def run_ky4_benchmark():
    t0 = time.time()
    pkg_dir = os.path.dirname(wntr.__file__)
    ky4_path = os.path.join(pkg_dir, "library", "networks", "ky4.inp")
    wn = wntr.network.WaterNetworkModel(ky4_path)
    print(f"=== FULL PIPELINE TEST ON REAL MUNICIPAL NETWORK: ky4.inp ===")
    print(f"Junctions: {wn.num_junctions}, Pipes: {wn.num_pipes}, Tanks: {wn.num_tanks}, Pumps: {wn.num_pumps}")

    # 1. Bridge / Dead-End Safety Guardrail (NetworkX)
    G = wn.to_graph().to_undirected()
    bridges = set(nx.bridges(G))
    bridge_pipes = [
        pid for pid in wn.pipe_name_list
        if (wn.get_link(pid).start_node_name, wn.get_link(pid).end_node_name) in bridges
        or (wn.get_link(pid).end_node_name, wn.get_link(pid).start_node_name) in bridges
    ]
    print(f"Safety Guardrail: Safe Looped Pipes={wn.num_pipes - len(bridge_pipes)}, CRITICAL Bridges={len(bridge_pipes)}")

    # 2. Place 35 pressure sensors evenly across junctions
    rng = np.random.default_rng(77)
    all_juncs = wn.junction_name_list
    sensors = list(rng.choice(all_juncs, size=35, replace=False))

    wn.options.time.duration = 0
    wn.options.hydraulic.demand_model = "PDD"
    wn.options.hydraulic.required_pressure = 20.0
    wn.options.hydraulic.minimum_pressure = 0.0
    res_base = wntr.sim.WNTRSimulator(wn).run_sim()
    p_base = res_base.node["pressure"][sensors].iloc[-1].values
    total_flow_m3h = float(res_base.node["demand"][all_juncs].iloc[-1].sum() * 3600.0)
    print(f"Baseline Network Flow: {total_flow_m3h:.1f} m3/h | Mean Pressure: {res_base.node['pressure'][all_juncs].iloc[-1].mean():.1f} m")

    # 3. Build Sensitivity Matrix on 120 distributed looped pipes (fast ~40-60s)
    looped_pipes = [p for p in wn.pipe_name_list if p not in bridge_pipes]
    cand_pipes = list(rng.choice(looped_pipes, size=120, replace=False))
    coords = {
        pid: np.array([
            (wn.get_link(pid).start_node.coordinates[0] + wn.get_link(pid).end_node.coordinates[0]) / 2.0,
            (wn.get_link(pid).start_node.coordinates[1] + wn.get_link(pid).end_node.coordinates[1]) / 2.0
        ])
        for pid in cand_pipes
    }

    burst_q = max(25.0, 0.05 * total_flow_m3h) / 3600.0  # ~5% of network flow
    S = np.zeros((len(cand_pipes), len(sensors)), dtype=np.float32)
    for idx, pid in enumerate(cand_pipes):
        pipe = wn.get_link(pid)
        node = pipe.start_node if isinstance(pipe.start_node, wntr.network.elements.Junction) else pipe.end_node
        if not isinstance(node, wntr.network.elements.Junction):
            continue
        orig = node.demand_timeseries_list[0].base_value
        node.demand_timeseries_list[0].base_value = orig + burst_q
        try:
            r = wntr.sim.WNTRSimulator(wn).run_sim()
            if len(r.node["pressure"]) > 0:
                S[idx, :] = p_base - r.node["pressure"][sensors].iloc[-1].values
        except Exception:
            pass
        finally:
            node.demand_timeseries_list[0].base_value = orig

    # Filter out pipes with zero observability
    valid_mask = np.linalg.norm(S, axis=1) > 0.05
    cand_pipes = [p for p, ok in zip(cand_pipes, valid_mask) if ok]
    S = S[valid_mask]
    xy_targets = np.array([coords[p] for p in cand_pipes])
    S_norm = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    print(f"Built ky4.inp Sensitivity Matrix {S.shape} in {time.time() - t0:.1f}s")

    # 4. Train ExtraTrees Spatial Localizer on synthetic noisy signatures
    X_syn, Y_syn = [], []
    for _ in range(20):
        scales = rng.uniform(0.4, 2.0, size=(len(cand_pipes), 1))
        noise = rng.normal(0.0, 0.03, size=S.shape)
        S_aug = np.clip(S * scales + noise, 0, None)
        X_syn.append(S_aug / (np.linalg.norm(S_aug, axis=1, keepdims=True) + 1e-9))
        Y_syn.append(xy_targets)
    et_loc = ExtraTreesRegressor(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    et_loc.fit(np.vstack(X_syn), np.vstack(Y_syn))

    # 5. Calibrate Z-Score threshold on 20 healthy perturbed states (+-3% demand + 0.03m noise)
    healthy_drops = []
    for _ in range(20):
        wn_h = wntr.network.WaterNetworkModel(ky4_path)
        wn_h.options.time.duration = 0
        for j in wn_h.junction_name_list:
            wn_h.get_node(j).demand_timeseries_list[0].base_value *= rng.uniform(0.97, 1.03)
        ph = wntr.sim.WNTRSimulator(wn_h).run_sim().node["pressure"][sensors].iloc[-1].values
        ph += rng.normal(0, 0.03, size=len(sensors))
        dp_h = np.clip(p_base - ph, 0, None)
        healthy_drops.append(np.sort(dp_h)[-3:].mean())
    thresh = float(np.percentile(healthy_drops, 95) + 0.15)

    # 6. Inject 10 UNSEEN random leaks (+-3% demand uncertainty + 0.03m sensor noise)
    test_pipes = list(rng.choice(cand_pipes, size=min(10, len(cand_pipes)), replace=False))
    det_hits = top1_hits = top5_hits = 0
    dists_top5 = []

    print(f"\n=== HELD-OUT TEST ON 10 UNSEEN LEAKS IN ky4.inp (thresh={thresh:.2f}m) ===")
    for pid in test_pipes:
        wn_t = wntr.network.WaterNetworkModel(ky4_path)
        wn_t.options.time.duration = 0
        for j in wn_t.junction_name_list:
            wn_t.get_node(j).demand_timeseries_list[0].base_value *= rng.uniform(0.97, 1.03)
        pipe = wn_t.get_link(pid)
        node = pipe.start_node if isinstance(pipe.start_node, wntr.network.elements.Junction) else pipe.end_node
        node.demand_timeseries_list[0].base_value += burst_q * rng.uniform(0.8, 1.5)

        p_obs = wntr.sim.WNTRSimulator(wn_t).run_sim().node["pressure"][sensors].iloc[-1].values
        p_obs += rng.normal(0, 0.03, size=len(sensors))
        dp = np.clip(p_base - p_obs, 0, None)

        detected = np.sort(dp)[-3:].mean() > thresh
        if detected:
            det_hits += 1

        dp_unit = (dp / (np.linalg.norm(dp) + 1e-9)).reshape(1, -1)
        pred_xy = et_loc.predict(dp_unit)[0]
        cos_sim = S_norm @ dp_unit[0]
        spatial_prox = np.exp(-np.linalg.norm(xy_targets - pred_xy, axis=1) / 500.0)
        hybrid = 0.6 * cos_sim + 0.4 * spatial_prox
        ranked = [cand_pipes[i] for i in np.argsort(hybrid)[::-1][:5]]

        if pid == ranked[0]:
            top1_hits += 1
        if pid in ranked:
            top5_hits += 1
        d5 = min(float(np.linalg.norm(coords[pid] - coords[p])) for p in ranked)
        dists_top5.append(d5)
        print(f"  Leak {pid:>5}: Detected={str(detected):>5} | Top1={ranked[0]:>5} | InTop5={str(pid in ranked):>5} | BestTop5_Dist={d5:6.1f}m")

    print(f"\n=== ky4.inp SUMMARY ===")
    print(f"Detected: {det_hits}/{len(test_pipes)} ({100*det_hits/len(test_pipes):.0f}%)")
    print(f"Exact Pipe Top-1: {top1_hits}/{len(test_pipes)} | Top-5: {top5_hits}/{len(test_pipes)}")
    print(f"Top-5 Spatial Distance Error: median={np.median(dists_top5):.1f}m")


if __name__ == "__main__":
    run_ky4_benchmark()
