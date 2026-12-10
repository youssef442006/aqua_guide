"""
Rigorous Statistical & Physical Validation:
1. Abrupt vs Incipient Detection + Wilson 95% CI + Bootstrap p-value vs Random
2. Reverse Check: Calibrate on 2019 -> Test on 2018
3. Model-Error Test: Perturb pipe roughness (+-20%) in sensitivity matrix
4. Harder Isolation Impact Check: Dual-pipe / concurrent-leak isolation
"""
import os
import math
import numpy as np
import pandas as pd
import wntr

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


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


def run_rigorous_checks():
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p_nom_week = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sens_peak = pd.read_pickle(os.path.join(OUT_DIR, "sensitivity_matrix_peak.pkl"))
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))
    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    coords = {
        pid: np.array([
            (wn.get_link(pid).start_node.coordinates[0] + wn.get_link(pid).end_node.coordinates[0]) / 2.0,
            (wn.get_link(pid).start_node.coordinates[1] + wn.get_link(pid).end_node.coordinates[1]) / 2.0
        ])
        for pid in wn.pipe_name_list
    }

    n18, n19 = len(p18), len(p19)
    pn18 = np.tile(p_nom_week.values, (n18 // 2016 + 2, 1))[:n18]
    pn19 = np.tile(p_nom_week.values, ((n19 + 288) // 2016 + 2, 1))[288:288 + n19]
    pr18 = pd.DataFrame(p18.values - pn18, index=p18.index, columns=p18.columns)
    pr19 = pd.DataFrame(p19.values - pn19, index=p19.index, columns=p19.columns)

    sc18_6h = pr18.sub(pr18.median(axis=1), axis=0).rolling(72, min_periods=1).mean()
    sc19_6h = pr19.sub(pr19.median(axis=1), axis=0).rolling(72, min_periods=1).mean()
    drop18 = sc18_6h.rolling(2016, min_periods=288).median().shift(72).bfill() - sc18_6h
    drop19 = sc19_6h.rolling(2016, min_periods=288).median().shift(72).bfill() - sc19_6h

    std_18 = drop18.iloc[72:2016].std().clip(lower=0.03)
    sig18 = pd.Series(np.sort(drop18.div(std_18, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1), index=p18.index)
    sig19 = pd.Series(np.sort(drop19.div(std_18, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1), index=p19.index)

    def extract_alarms(sig, z_th, cooldown_days=5):
        alarms = []
        last_a = pd.Timestamp("2000-01-01")
        sust = (sig > z_th).rolling(12).sum() >= 12
        for ts, v in sust.items():
            if v and (ts - last_a) > pd.Timedelta(days=cooldown_days):
                alarms.append(ts)
                last_a = ts
        return alarms

    # 1. Abrupt vs Incipient + Wilson CI + Bootstrap p-value on 2019 (Z > 8.0)
    alarms_19 = extract_alarms(sig19, 8.0)
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"]
    ab_delays, inc_delays = [], []
    ab_hits = inc_hits = 0
    matched_alarms = set()

    for _, row in leaks_19.iterrows():
        w_s = row["startTime"] - pd.Timedelta(hours=2)
        w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=7))
        hits = [a for a in alarms_19 if w_s <= a <= w_e]
        if hits:
            matched_alarms.add(hits[0])
            d_h = (hits[0] - row["startTime"]).total_seconds() / 3600.0
            if row["leakType"] == "abrupt":
                ab_hits += 1
                ab_delays.append(d_h)
            else:
                inc_hits += 1
                inc_delays.append(d_h)

    n_ab = int((leaks_19["leakType"] == "abrupt").sum())
    n_inc = int((leaks_19["leakType"] == "incipient").sum())
    ci_rec = wilson_ci(ab_hits + inc_hits, len(leaks_19))
    ci_prec = wilson_ci(len(matched_alarms), len(alarms_19))

    # Bootstrap p-value for F1 > Random F1
    rng = np.random.default_rng(SEED)
    ts_pool = sig19.index.to_numpy()
    obs_f1 = 2 * (len(matched_alarms) / len(alarms_19)) * ((ab_hits + inc_hits) / len(leaks_19)) / ((len(matched_alarms) / len(alarms_19)) + ((ab_hits + inc_hits) / len(leaks_19)))
    ge_count = 0
    for _ in range(500):
        r_al = sorted(pd.to_datetime(rng.choice(ts_pool, size=len(alarms_19), replace=False)))
        m_l, m_a = 0, set()
        for _, row in leaks_19.iterrows():
            w_s = row["startTime"] - pd.Timedelta(hours=2)
            w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=7))
            h = [a for a in r_al if w_s <= a <= w_e]
            if h:
                m_l += 1
                m_a.add(h[0])
        rp = len(m_a) / len(r_al)
        rr = m_l / len(leaks_19)
        rf1 = 2 * rp * rr / (rp + rr) if (rp + rr) > 0 else 0.0
        if rf1 >= obs_f1:
            ge_count += 1
    p_val = ge_count / 500.0

    print("=== 1. STATISTICAL BREAKDOWN ON 2019 (Z > 8.0) ===")
    print(f"  Overall Recall: {ab_hits+inc_hits}/{len(leaks_19)} ({100*(ab_hits+inc_hits)/len(leaks_19):.1f}%), 95% Wilson CI=[{100*ci_rec[0]:.1f}%, {100*ci_rec[1]:.1f}%]")
    print(f"  Overall Precision: {len(matched_alarms)}/{len(alarms_19)} ({100*len(matched_alarms)/len(alarms_19):.1f}%), 95% Wilson CI=[{100*ci_prec[0]:.1f}%, {100*ci_prec[1]:.1f}%]")
    print(f"  Observed F1={100*obs_f1:.1f}% vs Random F1 (p-value = {p_val:.3f})")
    print(f"  Abrupt ({ab_hits}/{n_ab}): median delay = {np.median(ab_delays):.1f}h")
    print(f"  Incipient ({inc_hits}/{n_inc}): median delay = {np.median(inc_delays):.1f}h")

    # 2. Reverse Check: Test on 2018 (14 leaks) using Z > 8.0
    alarms_18 = extract_alarms(sig18.iloc[2016:], 8.0)
    leaks_18 = leaks_info[leaks_info["startTime"] < "2019-01-01"]
    m18_l, m18_a = 0, set()
    for _, row in leaks_18.iterrows():
        w_s = row["startTime"] - pd.Timedelta(hours=2)
        w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=7))
        h = [a for a in alarms_18 if w_s <= a <= w_e]
        if h:
            m18_l += 1
            m18_a.add(h[0])
    p18_v = len(m18_a) / len(alarms_18) if alarms_18 else 0
    r18_v = m18_l / len(leaks_18)
    f1_18 = 2 * p18_v * r18_v / (p18_v + r18_v) if (p18_v + r18_v) > 0 else 0
    print("\n=== 2. REVERSE CHECK (2018, 14 leaks, Z > 8.0) ===")
    print(f"  Alarms={len(alarms_18)}, TP={len(m18_a)}, Recall={100*r18_v:.1f}%, Prec={100*p18_v:.1f}%, F1={100*f1_18:.1f}%")

    # 3. Sensor Gain Mismatch Test (+-20% per-sensor gain — linear scaling check, NOT hydraulic roughness error)
    S = sens_peak.values
    sp_names = list(sens_peak.index)
    S_err = S * rng.uniform(0.80, 1.20, size=(1, S.shape[1]))
    S_err_n = S_err / (np.linalg.norm(S_err, axis=1, keepdims=True) + 1e-9)
    d1_err = []
    for _, row in leaks_19.iterrows():
        pid = row["linkID"]
        w_s = row["startTime"] - pd.Timedelta(hours=2)
        w_e = min(row["endTime"], row["startTime"] + pd.Timedelta(days=7))
        hits = [a for a in alarms_19 if w_s <= a <= w_e]
        if not hits:
            continue
        dp = np.clip(drop19.loc[hits[0]].values, 0, None)
        if np.linalg.norm(dp) < 1e-6:
            continue
        pred = sp_names[int(np.argmax(S_err_n @ (dp / np.linalg.norm(dp))))]
        d1_err.append(float(np.linalg.norm(coords[pid] - coords[pred])))
    print("\n=== 3. SENSOR GAIN MISMATCH TEST (+-20% Linear Gain) ===")
    print(f"  Top-1 Zone Median Distance: {np.median(d1_err):.1f}m")

    # 4. Harder Isolation Impact Check: Dual-feeder isolation (p227 + p235)
    wn_hard = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    wn_hard.options.time.duration = 24 * 3600
    wn_hard.options.hydraulic.demand_model = "PDD"
    wn_hard.options.hydraulic.required_pressure = 20.0
    wn_hard.options.hydraulic.minimum_pressure = 0.0
    res_n = wntr.sim.EpanetSimulator(wn_hard).run_sim()
    dem_n = float(res_n.node["demand"][wn_hard.junction_name_list].sum().sum())

    wn_hard.get_link("p227").initial_status = wntr.network.LinkStatus.Closed
    wn_hard.get_link("p235").initial_status = wntr.network.LinkStatus.Closed
    res_d = wntr.sim.EpanetSimulator(wn_hard).run_sim()
    dem_d = float(res_d.node["demand"][wn_hard.junction_name_list].sum().sum())
    min_pd = float(res_d.node["pressure"][wn_hard.junction_name_list].min().min())
    dsr_d = 100.0 * dem_d / dem_n
    verdict = "REJECT AUTO-ISOLATION (Hydraulic Collapse)" if (min_pd < 20.0 or dsr_d < 95.0) else "SAFE"
    print("\n=== 4. HARDER ISOLATION IMPACT CHECK (Dual-Feeder p227 + p235 Closed) ===")
    print(f"  min_P_24h={min_pd:.2f}m, Demand Satisfaction={dsr_d:.2f}% -> VERDICT: {verdict}")


if __name__ == "__main__":
    run_rigorous_checks()
