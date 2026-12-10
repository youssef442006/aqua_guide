"""
AquaGuard AI — Clean, Reproducible, 2018-Supervised Evaluation Pipeline
Strict Temporal Split:
  - 2018 H1 (Jan-Jun): Train / Calibrate (EPANET residuals, Huber MNF, Sensitivity)
  - 2018 H2 (Jul-Dec): Validation (select Z-threshold on 2 real leak labels;
                       this is supervised calibration, NOT strict zero-oracle)
  - 2019 (Full Year):  Hold-out test (single-shot status UNVERIFIED; see
                       LIMITATIONS.md and outputs/audit/BLIND_TEST_ATTESTATION.md)
"""
import os
import numpy as np
import pandas as pd
import networkx as nx
import wntr
from sklearn.linear_model import HuberRegressor

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def parse_leakages_info(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                rows.append({
                    "linkID": parts[0],
                    "startTime": pd.to_datetime(parts[1]),
                    "endTime": pd.to_datetime(parts[2]),
                    "leakDiameter": float(parts[3]),
                    "leakType": parts[4],
                    "peakTime": pd.to_datetime(parts[5]),
                })
    return pd.DataFrame(rows)


def evaluate_alarms(alarms, leaks_df, match_days=7, n_random_trials=500, index_range=None):
    """One-to-one greedy matching (nearest in time) so TP is identical for Precision and Recall."""
    def score_one(alarm_list):
        used_alarms = set()
        delays = []
        for _, row in leaks_df.iterrows():
            w_s = row["startTime"] - pd.Timedelta(hours=2)
            w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=match_days))
            candidates = [(i, a) for i, a in enumerate(alarm_list) if i not in used_alarms and w_s <= a <= w_e]
            if candidates:
                best_i, best_a = min(candidates, key=lambda x: abs((x[1] - row["startTime"]).total_seconds()))
                used_alarms.add(best_i)
                delays.append((best_a - row["startTime"]).total_seconds() / 3600.0)
        tp = len(used_alarms)
        fp = len(alarm_list) - tp
        prec = tp / len(alarm_list) if alarm_list else 0.0
        rec = tp / len(leaks_df) if len(leaks_df) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        med_d = float(np.median(delays)) if delays else np.nan
        return prec, rec, f1, tp, fp, med_d

    prec, rec, f1, tp, fp, med_d = score_one(alarms)

    rand_precs, rand_recs, rand_f1s = [], [], []
    if index_range is not None and len(alarms) > 0:
        rng = np.random.default_rng(SEED)
        ts_pool = index_range.to_numpy()
        for _ in range(n_random_trials):
            r_alarms = sorted(pd.to_datetime(rng.choice(ts_pool, size=len(alarms), replace=False)))
            rp, rr, rf, _, _, _ = score_one(r_alarms)
            rand_precs.append(rp)
            rand_recs.append(rr)
            rand_f1s.append(rf)

    return {
        "n_alarms": len(alarms), "tp": tp, "fp": fp,
        "precision": prec, "recall": rec, "f1": f1, "median_delay_h": med_d,
        "rand_prec": float(np.mean(rand_precs)) if rand_precs else 0.0,
        "rand_rec": float(np.mean(rand_recs)) if rand_recs else 0.0,
        "rand_f1": float(np.mean(rand_f1s)) if rand_f1s else 0.0,
    }


def run_strict_pipeline():
    print("=================================================================")
    print("AQUAGUARD AI — 2018-SUPERVISED CALIBRATION -> 2019 HOLD-OUT TEST")
    print("=================================================================")

    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    f18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Flows.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    f19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Flows.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    l18 = pd.read_csv(os.path.join(DATA_DIR, "2018_Leakages.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    l19 = pd.read_csv(os.path.join(DATA_DIR, "2019_Leakages.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    sens_peak = pd.read_pickle(os.path.join(OUT_DIR, "sensitivity_matrix_peak.pkl"))
    p_nom_week = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    f_nom_week = pd.read_pickle(os.path.join(OUT_DIR, "f_nom_week.pkl"))
    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    coords = {
        pid: np.array([
            (wn.get_link(pid).start_node.coordinates[0] + wn.get_link(pid).end_node.coordinates[0]) / 2.0,
            (wn.get_link(pid).start_node.coordinates[1] + wn.get_link(pid).end_node.coordinates[1]) / 2.0
        ])
        for pid in wn.pipe_name_list
    }

    # --- 1. DETECTION & LOCALIZATION IN MATCHED EPANET RESIDUAL SPACE ---
    # Weekday calendar alignment: 2018-01-01 is Mon (offset=0), 2019-01-01 is Tue (offset=288)
    n18, n19 = len(p18), len(p19)
    pn18 = np.tile(p_nom_week.values, (n18 // 2016 + 2, 1))[:n18]
    pn19 = np.tile(p_nom_week.values, ((n19 + 288) // 2016 + 2, 1))[288:288 + n19]
    pr18 = pd.DataFrame(p18.values - pn18, index=p18.index, columns=p18.columns)
    pr19 = pd.DataFrame(p19.values - pn19, index=p19.index, columns=p19.columns)

    sc18 = pr18.sub(pr18.median(axis=1), axis=0)
    sc19 = pr19.sub(pr19.median(axis=1), axis=0)

    sc18_6h = sc18.rolling(72, min_periods=1).mean()
    sc19_6h = sc19.rolling(72, min_periods=1).mean()

    base18 = sc18_6h.rolling(2016, min_periods=288).median().shift(72).bfill()
    base19 = sc19_6h.rolling(2016, min_periods=288).median().shift(72).bfill()
    drop18 = base18 - sc18_6h
    drop19 = base19 - sc19_6h

    sensors = list(p18.columns)
    std_s = drop18.iloc[72:2016].std().clip(lower=0.03)
    z18 = drop18.div(std_s, axis=1).clip(lower=0)
    z19 = drop19.div(std_s, axis=1).clip(lower=0)
    sig18 = pd.Series(np.sort(z18.values, axis=1)[:, -3:].mean(axis=1), index=p18.index)
    sig19 = pd.Series(np.sort(z19.values, axis=1)[:, -3:].mean(axis=1), index=p19.index)

    def extract_alarms(sig, z_th, cooldown_days=5):
        alarms = []
        last_a = pd.Timestamp("2000-01-01")
        sust = (sig > z_th).rolling(12).sum() >= 12
        for ts, v in sust.items():
            if v and (ts - last_a) > pd.Timedelta(days=cooldown_days):
                alarms.append(ts)
                last_a = ts
        return alarms

    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    sig18_h2 = sig18.loc["2018-07-01":]
    print("\n[1] VALIDATION ON 2018 H2 (7-day match window — NO 2019 touched):")
    best_z, best_f1 = 7.0, -1.0
    for z_cand in [5.0, 6.5, 8.0, 10.0]:
        al = extract_alarms(sig18_h2, z_cand)
        ev = evaluate_alarms(al, leaks_18_h2, match_days=7, index_range=sig18_h2.index)
        print(f"  Z>{z_cand:4.1f}: Alarms={ev['n_alarms']:2d}, TP={ev['tp']}, Recall={100*ev['recall']:.1f}%, Prec={100*ev['precision']:.1f}%, F1={100*ev['f1']:.1f}% (Random F1={100*ev['rand_f1']:.1f}%)")
        if ev["f1"] >= best_f1:
            best_f1 = ev["f1"]
            best_z = z_cand

    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"]
    alarms_19 = extract_alarms(sig19, best_z)
    print(f"\n[2] HELD-OUT TEST ON 2019 (Z>{best_z} from 2018 H2) — MULTI-WINDOW:")
    for w_label, m_days in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
        evw = evaluate_alarms(alarms_19, leaks_19, match_days=m_days, index_range=sig19.index)
        print(f"  Window={w_label:>3} | TP={evw['tp']:2d}/{len(leaks_19)}, FP={evw['fp']:2d} | Rec={100*evw['recall']:5.1f}%, Prec={100*evw['precision']:5.1f}%, F1={100*evw['f1']:5.1f}% (Rand F1={100*evw['rand_f1']:5.1f}%)")
    ev19 = evaluate_alarms(alarms_19, leaks_19, match_days=7.0, index_range=sig19.index)

    # --- 2. LOCALIZATION AT t_alarm IN MATCHED EPANET SPACE ---
    S = sens_peak.values
    S_norm = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    sp_names = list(sens_peak.index)

    d1_list, d5_list = [], []
    top1_hits = top5_hits = 0
    for _, row in leaks_19.iterrows():
        pid = row["linkID"]
        w_s = row["startTime"] - pd.Timedelta(hours=2)
        w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=7))
        hits = [a for a in alarms_19 if w_s <= a <= w_e]
        if not hits:
            continue
        t_alarm = hits[0]
        dp = np.clip(drop19.loc[t_alarm].values, 0, None)
        if np.linalg.norm(dp) < 1e-6:
            continue
        cos = S_norm @ (dp / np.linalg.norm(dp))
        ranked = [sp_names[i] for i in np.argsort(cos)[::-1][:5]]
        if pid == ranked[0]:
            top1_hits += 1
        if pid in ranked:
            top5_hits += 1
        d1_list.append(float(np.linalg.norm(coords[pid] - coords[ranked[0]])))
        d5_list.append(min(float(np.linalg.norm(coords[pid] - coords[p])) for p in ranked))

    rng = np.random.default_rng(SEED)
    r1_meds, r5_meds = [], []
    for _ in range(500):
        r1, r5 = [], []
        for pid in leaks_19["linkID"]:
            picks = rng.choice(sp_names, size=5, replace=False)
            r1.append(np.linalg.norm(coords[pid] - coords[picks[0]]))
            r5.append(min(np.linalg.norm(coords[pid] - coords[p]) for p in picks))
        r1_meds.append(np.median(r1))
        r5_meds.append(np.median(r5))

    print(f"\n[3] LOCALIZATION AT t_alarm ({len(d1_list)}/{len(leaks_19)} detected leaks):")
    print(f"  Exact Pipe Top-1: {top1_hits}/{len(d1_list)} | Top-5: {top5_hits}/{len(d1_list)}")
    print(f"  Top-1 Distance: median={np.median(d1_list):.1f}m (Random-1={np.mean(r1_meds):.1f}m)")
    print(f"  Top-5 Distance: median={np.median(d5_list):.1f}m (Random-5={np.mean(r5_meds):.1f}m)")

    # --- 3. CONTROLLED DEGRADATION / STRESS TEST (Isolated RNG per cell) ---
    print("\n[4] CONTROLLED DEGRADATION CURVE (Fixed Seed Per Cell):")
    for noise_std in [0.0, 0.05, 0.15]:
        for drop_k in [0, 5, 10]:
            cell_rng = np.random.default_rng(1000 + int(round(noise_std * 100)) * 10 + drop_k)
            d1_deg = []
            keep_mask = np.ones(len(sensors), dtype=bool)
            if drop_k > 0:
                keep_mask[cell_rng.choice(len(sensors), size=drop_k, replace=False)] = False
            S_sub = S[:, keep_mask]
            S_sub_n = S_sub / (np.linalg.norm(S_sub, axis=1, keepdims=True) + 1e-9)
            for _, row in leaks_19.iterrows():
                pid = row["linkID"]
                w_s = row["startTime"] - pd.Timedelta(hours=2)
                w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=7))
                hits = [a for a in alarms_19 if w_s <= a <= w_e]
                if not hits:
                    continue
                t_alarm = hits[0]
                dp = np.clip(drop19.loc[t_alarm].values + cell_rng.normal(0, noise_std, size=len(sensors)), 0, None)[keep_mask]
                if np.linalg.norm(dp) < 1e-6:
                    continue
                cos = S_sub_n @ (dp / np.linalg.norm(dp))
                pred_p = sp_names[int(np.argmax(cos))]
                d1_deg.append(float(np.linalg.norm(coords[pid] - coords[pred_p])))
            if d1_deg:
                print(f"  Noise={noise_std:.2f}m, DroppedSensors={drop_k:2d}/33 -> Top-1 median={np.median(d1_deg):.1f}m")

    # --- 4. CORRECTED BRIDGE GUARDRAIL (Simple Graph nx.bridges) + DEMAND SATISFACTION ---
    G_simple = nx.Graph(wn.to_graph().to_undirected())
    bridges = set(nx.bridges(G_simple))
    bridge_pipes = [
        pid for pid in wn.pipe_name_list
        if (wn.get_link(pid).start_node_name, wn.get_link(pid).end_node_name) in bridges
        or (wn.get_link(pid).end_node_name, wn.get_link(pid).start_node_name) in bridges
    ]
    print(f"\n[5] CORRECTED HYDRAULIC GUARDRAIL (Simple Graph nx.bridges):")
    print(f"  Safe Looped Pipes: {wn.num_pipes - len(bridge_pipes)} | Critical Bridge Pipes: {len(bridge_pipes)}")

    for test_pid in ["p227", "p523", "p142"]:
        wn_t = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
        wn_t.options.time.duration = 24 * 3600
        wn_t.options.hydraulic.demand_model = "PDD"
        wn_t.options.hydraulic.required_pressure = 20.0
        wn_t.options.hydraulic.minimum_pressure = 0.0
        res_n = wntr.sim.EpanetSimulator(wn_t).run_sim()
        dem_n = float(res_n.node["demand"][wn_t.junction_name_list].sum().sum())

        wn_t.get_link(test_pid).initial_status = wntr.network.LinkStatus.Closed
        res_i = wntr.sim.EpanetSimulator(wn_t).run_sim()
        dem_i = float(res_i.node["demand"][wn_t.junction_name_list].sum().sum())
        min_pi = float(res_i.node["pressure"][wn_t.junction_name_list].min().min())
        dsr = 100.0 * dem_i / dem_n
        print(f"  Isolation Test {test_pid}: min_P_24h={min_pi:.2f}m, Demand Satisfaction={dsr:.2f}% -> {'SAFE WITHOUT PRV BOOST' if min_pi >= 20.0 else 'NEEDS REROUTE'}")

    # --- 5. MNF VOLUME ESTIMATION (2018 -> 2019 Hold-Out; single-shot unverified) ---
    def mnf_feats(f_df, l_df, offset):
        n = len(f_df)
        fn = np.tile(f_nom_week.values, ((n + offset) // 2016 + 2, 1))[offset:offset + n]
        fr = pd.DataFrame(f_df.values - fn, index=f_df.index, columns=f_df.columns)
        night = (fr.index.hour >= 1) & (fr.index.hour < 4)
        return fr[night].resample("1D").mean(), l_df.sum(axis=1)[night].resample("1D").mean(), l_df.sum(axis=1).resample("1D").mean() * 24.0

    X18, y18, _ = mnf_feats(f18, l18, 0)
    X19, y19, act19 = mnf_feats(f19, l19, 288)
    hub = HuberRegressor().fit(X18.values, y18.values)
    p19_rate = np.clip(hub.predict(X19.values), 0, None)
    mae19 = float(np.mean(np.abs(y19.values - p19_rate)))
    rel19 = 100.0 * abs((p19_rate * 24.0).sum() - act19.sum()) / act19.sum()
    print(f"\n[6] MNF VOLUME ESTIMATION (2018 -> 2019 Hold-Out; single-shot unverified):")
    print(f"  MAE={mae19:.2f} m3/h (on ~74.7 m3/h mean leak = {100*mae19/y19.mean():.1f}%), Annual Error={rel19:.2f}%")


if __name__ == "__main__":
    run_strict_pipeline()
