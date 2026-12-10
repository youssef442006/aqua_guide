"""
AquaGuard AI — Predictive Maintenance: Pipe Stress & Fatigue Risk Index
Computes pre-failure mechanical stress indicators strictly from 2018 SCADA pressures:
  1. Daily Cyclic Pressure Swing (P_max - P_min) -> fatigue
  2. Steep Pressure Transients (|dP/dt| > 1.5 m / 5min) -> water hammer surges
  3. Nighttime Over-Pressure (00:00-05:00) -> sustained wall stress
Validates whether 2018 high-stress pipes predict 2019 actual pipe breaks
(temporal hold-out; 2019 labels are not used to build the index).
"""
import os
import sys
import numpy as np
import pandas as pd
import wntr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")


def main():
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))
    leaks_19_pipes = set(leaks_info[leaks_info["startTime"] >= "2019-01-01"]["linkID"].tolist())

    wn = wntr.network.WaterNetworkModel(os.path.join(DATA_DIR, "L-TOWN.inp"))
    sensors = list(p18.columns)
    sensor_xy = np.array([wn.get_node(s).coordinates for s in sensors], dtype=np.float32)

    # 1. Sensor-level mechanical stress metrics on 2018
    daily_swing = p18.resample("1D").apply(lambda x: x.max() - x.min()).mean(axis=0)
    dp_dt = p18.diff().abs()
    hammer_rate = (dp_dt > 1.5).mean(axis=0) * 100.0  # % of 5-min steps with >1.5m jump
    night_mask = (p18.index.hour >= 0) & (p18.index.hour < 5)
    night_p95 = p18.loc[night_mask].quantile(0.95)

    def z_norm(s):
        return (s - s.mean()) / (s.std() + 1e-8)

    sensor_stress_raw = 0.40 * z_norm(daily_swing) + 0.35 * z_norm(hammer_rate) + 0.25 * z_norm(night_p95)
    # Map to 0-100 risk score
    s_min, s_max = sensor_stress_raw.min(), sensor_stress_raw.max()
    sensor_risk = 100.0 * (sensor_stress_raw - s_min) / (s_max - s_min + 1e-8)

    # 2. Interpolate stress score to all 905 pipes via Inverse-Distance Weighting (IDW) over top-3 nearest sensors
    rows = []
    for pid in wn.pipe_name_list:
        lk = wn.get_link(pid)
        c1, c2 = lk.start_node.coordinates, lk.end_node.coordinates
        pxy = np.array([(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0], dtype=np.float32)
        dists = np.linalg.norm(sensor_xy - pxy, axis=1)
        top3 = np.argsort(dists)[:3]
        w = 1.0 / np.maximum(dists[top3], 10.0)
        w /= w.sum()
        pipe_risk = float((w * sensor_risk.values[top3]).sum())
        rows.append({
            "pipe_id": pid,
            "diameter_mm": round(float(lk.diameter * 1000.0), 1),
            "length_m": round(float(lk.length), 1),
            "roughness": round(float(lk.roughness), 1),
            "stress_risk_score": round(pipe_risk, 2),
            "broke_in_2019": int(pid in leaks_19_pipes),
        })

    df = pd.DataFrame(rows).sort_values("stress_risk_score", ascending=False).reset_index(drop=True)
    df.to_csv(os.path.join(OUT_DIR, "pipe_stress_risk_2019.csv"), index=False)

    broke = df[df["broke_in_2019"] == 1]["stress_risk_score"]
    safe = df[df["broke_in_2019"] == 0]["stress_risk_score"]
    top20_n = int(0.20 * len(df))
    top30_n = int(0.30 * len(df))
    cap20 = df.iloc[:top20_n]["broke_in_2019"].sum()
    cap30 = df.iloc[:top30_n]["broke_in_2019"].sum()

    print("=== PIPE STRESS & FATIGUE RISK INDEX (2018 -> 2019 TEMPORAL HOLD-OUT) ===")
    print(f"  2019 Broken Pipes (n={len(broke)}): Mean Risk={broke.mean():.2f}, Median={broke.median():.2f}")
    print(f"  Non-Broken Pipes (n={len(safe)}):  Mean Risk={safe.mean():.2f}, Median={safe.median():.2f}")
    print(f"  Top-20% Highest-Risk Pipes Capture: {cap20}/19 ({100*cap20/19:.1f}% of 2019 breaks)")
    print(f"  Top-30% Highest-Risk Pipes Capture: {cap30}/19 ({100*cap30/19:.1f}% of 2019 breaks)")
    print("  Saved: outputs/pipe_stress_risk_2019.csv")


if __name__ == "__main__":
    main()
