"""
AquaGuard AI — Controlled Sensor Dropout Stress Test (2019 Hold-Out)
Tests robustness of Onset ST-GCN when 0, 3, 5, or 10 pressure sensors fail completely.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms
from train_onset_detector import (
    SpatioTemporalLeakNet,
    build_network_info,
    compute_features,
    predict_series,
    extract_alarms,
    wilson_ci,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "BattLeDIM-master")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    p_nom_df = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    sensor_coords, A_norm, _, c_min, c_scale, _, _ = build_network_info(p_nom_df.columns)
    sensor_coords_norm = ((sensor_coords - c_min) / c_scale).astype(np.float32)

    model = SpatioTemporalLeakNet(A_norm, sensor_coords_norm).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "onset_detector_model.pt"), map_location=DEVICE, weights_only=True))

    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))
    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"].copy()

    p18_raw = p18[p_nom_df.columns].values.astype(np.float32)
    pr18_w1 = p18_raw[:2016] - p_nom_df.values.astype(np.float32)
    sc18_w1 = pr18_w1 - np.median(pr18_w1, axis=1, keepdims=True)
    static_offset = np.median(sc18_w1, axis=0, keepdims=True).astype(np.float32)

    feat19 = compute_features(
        p19[p_nom_df.columns].values.astype(np.float32),
        p_nom_df.values.astype(np.float32),
        day_offset_steps=288,
        static_offset=static_offset,
    )

    print("=== ST-GCN SENSOR DROPOUT STRESS TEST (2019 HOLD-OUT, prob>0.9, consec=12) ===")
    for drop_k in [0, 3, 5, 10]:
        f_test = feat19.copy()
        if drop_k > 0:
            rng = np.random.default_rng(100 + drop_k)
            dropped = rng.choice(33, size=drop_k, replace=False)
            # Zero out failed sensors (message passing in GCN compensates via neighbors)
            f_test[:, dropped, :] = 0.0
        probs, _, _ = predict_series(model, f_test, np.zeros((len(f_test), 6), dtype=np.float32))
        al = extract_alarms(pd.Series(probs, index=p19.index), 0.90, min_consec=12, cooldown_days=5)
        ev = evaluate_alarms(al, leaks_19, match_days=7.0, n_random_trials=100, index_range=p19.index)
        ci = wilson_ci(ev["tp"], 19)
        print(f"  Dropped={drop_k:2d}/33 sensors | TP={ev['tp']:2d}/19, FP={ev['fp']:2d} | Rec={100*ev['recall']:5.1f}% CI=[{100*ci[0]:.1f}%,{100*ci[1]:.1f}%] | Prec={100*ev['precision']:5.1f}% | F1={100*ev['f1']:5.1f}%")


if __name__ == "__main__":
    main()
