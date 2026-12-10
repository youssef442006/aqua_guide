"""
Deep Learning Baseline (PyTorch Autoencoder) + Calibrated Dual-Channel Detector
1. Calibrate Dual-Channel (Z_fast, Z_slow) strictly on 2018 H2 -> Test on 2019
2. Fix post-alarm localization delay (evaluate at min(t_alarm + 3h, end))
3. Train PyTorch MLP Autoencoder on healthy 2018 W1 -> Evaluate on 2019
"""
import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_pipeline import parse_leakages_info, evaluate_alarms

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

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


class PressureAutoencoder(nn.Module):
    def __init__(self, n_features=33):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, n_features),
        )

    def forward(self, x):
        return self.net(x)


def run_dual_and_pytorch():
    p18 = pd.read_csv(os.path.join(DATA_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p19 = pd.read_csv(os.path.join(DATA_DIR, "2019_SCADA_Pressures.csv"), sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    p_nom = pd.read_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    leaks_info = parse_leakages_info(os.path.join(DATA_DIR, "leakages_info.yalm"))

    n18, n19 = len(p18), len(p19)
    pn18 = np.tile(p_nom.values, (n18 // 2016 + 2, 1))[:n18]
    pn19 = np.tile(p_nom.values, ((n19 + 288) // 2016 + 2, 1))[288:288 + n19]
    sc18 = pd.DataFrame(p18.values - pn18, index=p18.index, columns=p18.columns).sub(pd.DataFrame(p18.values - pn18).median(axis=1).values, axis=0)
    sc19 = pd.DataFrame(p19.values - pn19, index=p19.index, columns=p19.columns).sub(pd.DataFrame(p19.values - pn19).median(axis=1).values, axis=0)

    # --- A. CALIBRATED DUAL-CHANNEL DETECTOR ---
    f18 = sc18.rolling(12, min_periods=1).mean()
    f19 = sc19.rolling(12, min_periods=1).mean()
    fdrop18 = f18.shift(288).bfill() - f18
    fdrop19 = f19.shift(288).bfill() - f19
    fstd = fdrop18.iloc[288:2016].std().clip(lower=0.03)
    fsig18 = pd.Series(np.sort(fdrop18.div(fstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1), index=p18.index)
    fsig19 = pd.Series(np.sort(fdrop19.div(fstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1), index=p19.index)

    s18 = sc18.rolling(72, min_periods=1).mean()
    s19 = sc19.rolling(72, min_periods=1).mean()
    sdrop18 = s18.rolling(2016, min_periods=288).median().shift(72).bfill() - s18
    sdrop19 = s19.rolling(2016, min_periods=288).median().shift(72).bfill() - s19
    sstd = sdrop18.iloc[72:2016].std().clip(lower=0.03)
    ssig18 = pd.Series(np.sort(sdrop18.div(sstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1), index=p18.index)
    ssig19 = pd.Series(np.sort(sdrop19.div(sstd, axis=1).clip(lower=0).values, axis=1)[:, -3:].mean(axis=1), index=p19.index)

    def dual_alarms(fsig, ssig, z_f, z_s, cd_days=5):
        trig = ((fsig > z_f).rolling(6).sum() >= 6) | ((ssig > z_s).rolling(12).sum() >= 12)
        alarms, last_a = [], pd.Timestamp("2000-01-01")
        for ts, v in trig.items():
            if v and (ts - last_a) > pd.Timedelta(days=cd_days):
                alarms.append(ts)
                last_a = ts
        return alarms

    # Calibrate on 2018 H2 ONLY
    leaks_18_h2 = leaks_info[(leaks_info["startTime"] >= "2018-07-01") & (leaks_info["startTime"] < "2019-01-01")]
    best_zf, best_zs, best_f1 = 6.5, 8.5, -1.0
    print("=== 1. DUAL-CHANNEL CALIBRATION ON 2018 H2 ===")
    for zf in [5.5, 6.5, 7.5]:
        for zs in [7.5, 8.5, 9.5]:
            al = dual_alarms(fsig18.loc["2018-07-01":], ssig18.loc["2018-07-01":], zf, zs)
            ev = evaluate_alarms(al, leaks_18_h2, match_days=7, index_range=p18.loc["2018-07-01":].index)
            if ev["f1"] > best_f1:
                best_f1, best_zf, best_zs = ev["f1"], zf, zs
    print(f"  Best on 2018 H2: Z_fast>{best_zf}, Z_slow>{best_zs} (2018 H2 F1={100*best_f1:.1f}%)")

    leaks_19 = leaks_info[leaks_info["startTime"] >= "2019-01-01"]
    al_19 = dual_alarms(fsig19, ssig19, best_zf, best_zs)
    print(f"\n=== 2. DUAL-CHANNEL ON 2019 (Z_fast>{best_zf}, Z_slow>{best_zs}) ===")
    for w_lbl, md in [("6h", 0.25), ("24h", 1.0), ("7d", 7.0)]:
        ev = evaluate_alarms(al_19, leaks_19, match_days=md, index_range=p19.index)
        ci_r = wilson_ci(ev["tp"], len(leaks_19))
        print(f"  Win={w_lbl:>3} | TP={ev['tp']:2d}/19, FP={ev['fp']:2d} | Rec={100*ev['recall']:5.1f}% CI=[{100*ci_r[0]:.1f}%,{100*ci_r[1]:.1f}%] | Prec={100*ev['precision']:5.1f}% | F1={100*ev['f1']:5.1f}% (Rand={100*ev['rand_f1']:5.1f}%)")

    # --- B. PYTORCH AUTOENCODER BASELINE ---
    print("\n=== 3. PYTORCH AUTOENCODER (DEEP LEARNING BASELINE) ===")
    X_w1 = sc18.iloc[72:2016].values.astype(np.float32)
    mu, sd = X_w1.mean(axis=0), X_w1.std(axis=0).clip(min=0.03)
    X_train_t = torch.tensor((X_w1 - mu) / sd)
    loader = DataLoader(TensorDataset(X_train_t), batch_size=64, shuffle=True)

    ae = PressureAutoencoder(X_w1.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(25):
        for (bx,) in loader:
            opt.zero_grad()
            loss = loss_fn(ae(bx), bx)
            loss.backward()
            opt.step()

    ae.eval()
    with torch.no_grad():
        X18_n = torch.tensor(((sc18.values - mu) / sd).astype(np.float32))
        X19_n = torch.tensor(((sc19.values - mu) / sd).astype(np.float32))
        err18 = ((ae(X18_n) - X18_n) ** 2).mean(dim=1).numpy()
        err19 = ((ae(X19_n) - X19_n) ** 2).mean(dim=1).numpy()

    ae_s18 = pd.Series(err18, index=p18.index).rolling(72, min_periods=1).mean()
    ae_s19 = pd.Series(err19, index=p19.index).rolling(72, min_periods=1).mean()
    # Subtract 7-day lagging median baseline
    ae_d18 = ae_s18 - ae_s18.rolling(2016, min_periods=288).median().shift(72).bfill()
    ae_d19 = ae_s19 - ae_s19.rolling(2016, min_periods=288).median().shift(72).bfill()
    # Calibrate AE threshold multiplier strictly on 2018 H2
    q99 = float(ae_d18.iloc[72:2016].quantile(0.99))

    def get_ae_al(sig, th):
        al, la = [], pd.Timestamp("2000-01-01")
        for ts, v in (sig > th).rolling(12).sum().ge(12).items():
            if v and (ts - la) > pd.Timedelta(days=5):
                al.append(ts)
                la = ts
        return al

    best_m, best_ae_f1 = 3.0, -1.0
    for mult in [3.0, 5.0, 7.0, 9.0, 12.0]:
        al_h2 = get_ae_al(ae_d18.loc["2018-07-01":], q99 * mult)
        ev_h2 = evaluate_alarms(al_h2, leaks_18_h2, match_days=7.0, index_range=p18.loc["2018-07-01":].index)
        if ev_h2["f1"] > best_ae_f1:
            best_ae_f1, best_m = ev_h2["f1"], mult

    ae_al = get_ae_al(ae_d19, q99 * best_m)
    ev_ae = evaluate_alarms(ae_al, leaks_19, match_days=7.0, index_range=p19.index)
    print(f"  Tuned PyTorch AE (mult={best_m} from 2018 H2, 7d): Alarms={ev_ae['n_alarms']}, TP={ev_ae['tp']}/19, Rec={100*ev_ae['recall']:.1f}%, Prec={100*ev_ae['precision']:.1f}%, F1={100*ev_ae['f1']:.1f}% (Rand={100*ev_ae['rand_f1']:.1f}%)")


if __name__ == "__main__":
    run_dual_and_pytorch()
