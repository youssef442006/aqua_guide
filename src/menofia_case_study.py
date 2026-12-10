import os
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M_DIR = os.path.join(ROOT, "raw_data_menofia")


def analyze_menofia():
    print("=== 1. SIRS EL-LAYAN SCADA STATIONS ===")
    for fname in ["sirsi ALBAHARY .xlsx", "sirsi OLD .xlsx", "sirsi new.xlsx"]:
        path = os.path.join(M_DIR, fname)
        df = pd.read_excel(path, header=1)
        df["DATA"] = pd.to_datetime(df["DATA"], errors="coerce")
        df["FLOW"] = pd.to_numeric(df["FLOW"], errors="coerce")
        df["PRESSURE"] = pd.to_numeric(df["PRESSURE"], errors="coerce")
        df = df.dropna(subset=["DATA", "FLOW", "PRESSURE"]).sort_values("DATA").reset_index(drop=True)

        # Pump active vs off
        active = df[df["FLOW"] > 0]
        zero_flow = (df["FLOW"] == 0).sum()

        # Hydraulic signature of potential burst/anomaly while pump is active:
        # High flow (> mean + 1.5*std) AND low pressure (< mean - 1.5*std)
        if len(active) > 5:
            f_mu, f_sd = active["FLOW"].mean(), active["FLOW"].std()
            p_mu, p_sd = active["PRESSURE"].mean(), active["PRESSURE"].std()
            burst_suspects = active[
                (active["FLOW"] > f_mu + 1.5 * f_sd) & (active["PRESSURE"] < p_mu - 1.5 * p_sd)
            ]
            low_p = active[active["PRESSURE"] < p_mu - 2.0 * p_sd]
        else:
            f_mu = f_sd = p_mu = p_sd = 0
            burst_suspects = pd.DataFrame()
            low_p = pd.DataFrame()

        print(f"\nStation: {fname}")
        print(f"  Total rows: {len(df)} | Pump OFF (Flow=0): {zero_flow} | Pump ON: {len(active)}")
        print(f"  Active Flow (m3/h): mean={f_mu:.2f}, std={f_sd:.2f}, min={active['FLOW'].min():.2f}, max={active['FLOW'].max():.2f}")
        print(f"  Active Pressure (bar): mean={p_mu:.2f}, std={p_sd:.2f}, min={active['PRESSURE'].min():.2f}, max={active['PRESSURE'].max():.2f}")
        print(f"  Low-pressure anomalies (< mean-2std): {len(low_p)}")
        print(f"  Combined High-Flow + Low-Pressure burst suspects: {len(burst_suspects)}")
        if len(burst_suspects) > 0:
            print(burst_suspects[["DATA", "FLOW", "PRESSURE"]].to_string(index=False))

    print("\n=== 2. MONTHLY WATER LOSS REPORTS (JULY - AUG - SEP) ===")
    for m_name, fname in [
        ("July", "Water_Consumption_Report_July.xlsx"),
        ("August", "Water_Consumption_Report_Augest.xlsx"),
        ("September", "Water_Consumption_Report_September.xlsx"),
    ]:
        df = pd.read_excel(os.path.join(M_DIR, fname), header=3)
        # Print summary row or totals
        print(f"  {m_name}: shape={df.shape}")
        # Extract rows where first col is numeric (1..14)
        valid = df[pd.to_numeric(df.iloc[:, 0], errors="coerce").notna()]
        total_breaks = pd.to_numeric(valid.iloc[:, 3], errors="coerce").sum()
        total_lost_m3 = pd.to_numeric(valid.iloc[:, 5], errors="coerce").sum()
        total_flush_m3 = pd.to_numeric(valid.iloc[:, 7], errors="coerce").sum()
        total_complaints = pd.to_numeric(valid.iloc[:, 9], errors="coerce").sum()
        print(
            f"    Breaks={int(total_breaks)}, Lost_from_breaks={total_lost_m3:.0f} m3, "
            f"Flushing={total_flush_m3:.0f} m3, Quality_complaints={int(total_complaints)}"
        )


if __name__ == "__main__":
    analyze_menofia()
