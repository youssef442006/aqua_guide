"""
AquaGuard AI — Maquette GIS Onboarding & Flow-Balance Engine
Reads gis_maquette/Smart_Water_Maket_v2_3.gpkg directly (sqlite3) and runs a
noise-resilient Zone Mass-Balance + EWMA detector for live YF-S401 flow sensors.
"""
import os
import sqlite3
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPKG_PATH = os.path.join(BASE_DIR, "gis_maquette", "Smart_Water_Maket_v2_3.gpkg")


class MaquetteEngine:
    def __init__(self, gpkg_path=GPKG_PATH, ewma_alpha=0.25, noise_margin_lpm=0.08):
        self.gpkg_path = gpkg_path
        self.alpha = ewma_alpha
        self.noise_margin_lpm = noise_margin_lpm
        self.load_gis()

    def load_gis(self):
        con = sqlite3.connect(self.gpkg_path)
        self.zones = pd.read_sql_query("SELECT zone, name, in_sensor, out_sensor, leak_node, leak_valve, n_pipes FROM zones", con)
        self.nodes = pd.read_sql_query("SELECT node_id, zone, kind, x_m, y_m, elevation_m, base_demand_lpm, has_flow_sensor FROM nodes", con)
        self.pipes = pd.read_sql_query("SELECT pipe_id, from_id, to_id, zone, kind, length_m, diameter_mm, inner_diameter_mm, material FROM pipes", con)
        self.equipment = pd.read_sql_query("SELECT device_id, node_id, zone, kind, model, range_min_lpm, range_max_lpm FROM equipment", con)
        self.scenarios = pd.read_sql_query("SELECT * FROM scenarios", con)
        self.scenario_results = pd.read_sql_query("SELECT * FROM scenario_results", con)
        con.close()

    def detect_zone_stream(self, df_flow, z_threshold=3.0):
        """
        df_flow: DataFrame with columns ['f_a_in','f_a_out','f_b_in','f_b_out','f_c_in','f_c_out'] (L/min).
        Uses EWMA-smoothed residual (f_in - f_out) with adaptive baseline + noise margin.
        """
        alerts = {}
        for z in ["A", "B", "C"]:
            zl = z.lower()
            diff = df_flow[f"f_{zl}_in"] - df_flow[f"f_{zl}_out"]
            ewma = diff.ewm(alpha=self.alpha, adjust=False).mean()
            # Estimate baseline noise std from first 30 samples (commissioning)
            base_mu = float(ewma.iloc[:30].mean())
            base_sd = max(float(ewma.iloc[:30].std()), 0.02)
            thr = max(base_mu + z_threshold * base_sd, base_mu + self.noise_margin_lpm)
            is_leak = (ewma > thr).rolling(5, min_periods=1).sum() >= 5
            alerts[z] = {
                "max_loss_lpm": round(float(ewma.max() - base_mu), 3),
                "threshold_lpm": round(thr, 3),
                "leak_detected": bool(is_leak.any()),
                "first_alarm_step": int(np.argmax(is_leak.values)) if is_leak.any() else -1,
            }
        return alerts

    def benchmark_all_scenarios(self, sensor_noise_std=0.03):
        rng = np.random.default_rng(42)
        tp = fp = fn = tn = 0
        rows = []
        for _, sc in self.scenarios.iterrows():
            sid = sc["scenario_id"]
            sub = self.scenario_results[self.scenario_results["scenario_id"] == sid]
            base = sub[sub["phase"] == "baseline"].iloc[0]
            peak = sub[sub["phase"] == "event_peak"].iloc[0]
            true_zones = set() if peak["zones_showing_loss"] == "none" else set(str(peak["zones_showing_loss"]).split("|"))

            # Simulate 300s (1 Hz): 120s baseline + 180s event_peak + YF-S401 realistic noise
            T = 300
            data = {}
            for z in ["a", "b", "c"]:
                fin = np.concatenate([np.full(120, float(base[f"f_{z}_in"])), np.full(180, float(peak[f"f_{z}_in"]))])
                fout = np.concatenate([np.full(120, float(base[f"f_{z}_out"])), np.full(180, float(peak[f"f_{z}_out"]))])
                data[f"f_{z}_in"] = np.clip(fin + rng.normal(0, sensor_noise_std, T), 0, None)
                data[f"f_{z}_out"] = np.clip(fout + rng.normal(0, sensor_noise_std, T), 0, None)

            res = self.detect_zone_stream(pd.DataFrame(data))
            pred_zones = {z for z, info in res.items() if info["leak_detected"]}
            for z in ["A", "B", "C"]:
                if z in true_zones and z in pred_zones:
                    tp += 1
                elif z not in true_zones and z in pred_zones:
                    fp += 1
                elif z in true_zones and z not in pred_zones:
                    fn += 1
                else:
                    tn += 1
            rows.append({"scenario": sid, "true_zones": "|".join(sorted(true_zones)) or "none", "pred_zones": "|".join(sorted(pred_zones)) or "none"})

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return pd.DataFrame(rows), prec, rec, f1, tp, fp, fn


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Maquette GIS Onboarding & Flow-Balance Engine")
    parser.add_argument("--csv", type=str, default=None, help="Optional real ESP32 YF-S401 CSV log to calibrate/analyze")
    args = parser.parse_args()

    eng = MaquetteEngine()
    print("=== MAQUETTE GIS ONBOARDING (Smart_Water_Maket_v2_3.gpkg) ===")
    print(f"  Loaded: {len(eng.nodes)} nodes, {len(eng.pipes)} pipes, {len(eng.zones)} zones, {len(eng.equipment)} devices")
    if args.csv:
        df_real = pd.read_csv(args.csv)
        res = eng.detect_zone_stream(df_real)
        print(f"=== LIVE ESP32 CALIBRATION & DETECTION ({args.csv}) ===")
        for z, info in res.items():
            print(f"  Zone {z}: leak={info['leak_detected']} | max_loss={info['max_loss_lpm']} L/min | thr={info['threshold_lpm']} L/min | step={info['first_alarm_step']}")
        return

    df_res, prec, rec, f1, tp, fp, fn = eng.benchmark_all_scenarios(sensor_noise_std=0.03)
    print(f"  16-Scenario Noisy YF-S401 Benchmark (3 zones x 16 = 48 zone-tests):")
    print(f"    TP={tp}, FP={fp}, FN={fn} | Precision={100*prec:.1f}% | Recall={100*rec:.1f}% | F1={100*f1:.1f}%")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
