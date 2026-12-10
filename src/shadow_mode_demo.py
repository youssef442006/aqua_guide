"""
AquaGuard AI — Shadow Mode Field Calibration Demo
Tests silent Shadow Mode commissioning (learn local baseline + sensor bias + pump-off masking)
before arming alerts on:
  1. Real Egyptian SCADA (Sirs El-Layan, Menofia: 3 stations, irregular logs & pump outages)
  2. Uncalibrated Noisy Maquette (Smart_Water_Maket_v2_3.gpkg with YF-S401 bias & noise)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maquette_engine import MaquetteEngine

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M_DIR = os.path.join(BASE_DIR, "raw_data_menofia")


def shadow_mode_menofia():
    print("=== 1. SHADOW MODE ON REAL MENOFIA SCADA (40% Silent Calibration -> 60% Live) ===")
    for fname in ["sirsi ALBAHARY .xlsx", "sirsi OLD .xlsx", "sirsi new.xlsx"]:
        df = pd.read_excel(os.path.join(M_DIR, fname), header=1)
        df["DATA"] = pd.to_datetime(df["DATA"], errors="coerce")
        df["FLOW"] = pd.to_numeric(df["FLOW"], errors="coerce")
        df["PRESSURE"] = pd.to_numeric(df["PRESSURE"], errors="coerce")
        df = df.dropna(subset=["DATA", "FLOW", "PRESSURE"]).sort_values("DATA").reset_index(drop=True)

        split = int(0.40 * len(df))
        shadow_df = df.iloc[:split]
        live_df = df.iloc[split:]

        # Shadow mode learns ONLY from pump-ON intervals (FLOW > 5 m3/h)
        sh_on = shadow_df[shadow_df["FLOW"] > 5.0]
        lv_on = live_df[live_df["FLOW"] > 5.0]

        f_med, f_iqr = sh_on["FLOW"].median(), max(sh_on["FLOW"].quantile(0.75) - sh_on["FLOW"].quantile(0.25), 5.0)
        p_med, p_iqr = sh_on["PRESSURE"].median(), max(sh_on["PRESSURE"].quantile(0.75) - sh_on["PRESSURE"].quantile(0.25), 0.15)

        # Robust Z-score in live phase: high flow AND low pressure -> burst suspect
        z_f = (lv_on["FLOW"] - f_med) / (0.7413 * f_iqr)
        z_p = (p_med - lv_on["PRESSURE"]) / (0.7413 * p_iqr)
        suspects = lv_on[(z_f > 2.0) & (z_p > 2.0)]

        print(f"\nStation: {fname}")
        print(f"  Shadow phase: {len(shadow_df)} rows ({len(sh_on)} pump-ON) -> Baseline Flow={f_med:.1f} m3/h, Press={p_med:.2f} bar")
        print(f"  Live phase:   {len(live_df)} rows ({len(lv_on)} pump-ON) -> Burst alerts={len(suspects)}")
        if len(suspects) > 0:
            print(suspects[["DATA", "FLOW", "PRESSURE"]].to_string(index=False))


def shadow_mode_maquette_uncalibrated():
    print("\n=== 2. SHADOW MODE ON UNCALIBRATED MAQUETTE (YF-S401 Sensor Bias +0.18 L/min & 0.05 Noise) ===")
    eng = MaquetteEngine(ewma_alpha=0.25, noise_margin_lpm=0.08)
    rng = np.random.default_rng(99)

    # Inject realistic uncalibrated sensor bias (e.g. Zone A out-sensor reads 0.18 L/min lower even with NO leak)
    bias = {"f_a_in": 0.0, "f_a_out": -0.18, "f_b_in": 0.05, "f_b_out": -0.07, "f_c_in": 0.0, "f_c_out": -0.12}

    tp_no = fp_no = fn_no = 0
    tp_sh = fp_sh = fn_sh = 0

    for _, sc in eng.scenarios.iterrows():
        sid = sc["scenario_id"]
        sub = eng.scenario_results[eng.scenario_results["scenario_id"] == sid]
        base = sub[sub["phase"] == "baseline"].iloc[0]
        peak = sub[sub["phase"] == "event_peak"].iloc[0]
        true_zones = set() if peak["zones_showing_loss"] == "none" else set(str(peak["zones_showing_loss"]).replace(",", "|").split("|"))

        T = 300  # 120s Shadow Mode baseline + 180s Live event
        data = {}
        for z in ["a", "b", "c"]:
            for side in ["in", "out"]:
                col = f"f_{z}_{side}"
                sig = np.concatenate([np.full(120, float(base[col])), np.full(180, float(peak[col]))])
                data[col] = np.clip(sig + bias[col] + rng.normal(0, 0.04, T), 0, None)
        df_flow = pd.DataFrame(data)

        # A) WITHOUT Shadow Mode (naive threshold diff > 0.08 L/min)
        pred_no = set()
        for z in ["A", "B", "C"]:
            ew = (df_flow[f"f_{z.lower()}_in"] - df_flow[f"f_{z.lower()}_out"]).ewm(alpha=0.25).mean()
            if ((ew > 0.08).rolling(5).sum() >= 5).any():
                pred_no.add(z)

        # B) WITH Shadow Mode (learns bias & noise from first 60s silent window)
        res_sh = eng.detect_zone_stream(df_flow, z_threshold=3.5)
        pred_sh = {z for z, info in res_sh.items() if info["leak_detected"]}

        for z in ["A", "B", "C"]:
            tp_no += (z in true_zones and z in pred_no)
            fp_no += (z not in true_zones and z in pred_no)
            fn_no += (z in true_zones and z not in pred_no)
            tp_sh += (z in true_zones and z in pred_sh)
            fp_sh += (z not in true_zones and z in pred_sh)
            fn_sh += (z in true_zones and z not in pred_sh)

    def metrics(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f

    p0, r0, f0 = metrics(tp_no, fp_no, fn_no)
    p1, r1, f1 = metrics(tp_sh, fp_sh, fn_sh)
    print(f"  WITHOUT Shadow Mode: TP={tp_no}, FP={fp_no}, FN={fn_no} | Prec={100*p0:.1f}%, Rec={100*r0:.1f}%, F1={100*f0:.1f}%")
    print(f"  WITH Shadow Mode:    TP={tp_sh}, FP={fp_sh}, FN={fn_sh} | Prec={100*p1:.1f}%, Rec={100*r1:.1f}%, F1={100*f1:.1f}%")


if __name__ == "__main__":
    shadow_mode_menofia()
    shadow_mode_maquette_uncalibrated()
