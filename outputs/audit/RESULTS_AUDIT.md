# AquaGuard AI — Results Audit

Generated: **2026-12-09T17:50:32+02:00** by `src/results_audit.py`

This file is generated from saved artifacts. Every number below is either recomputed here or explicitly flagged as **not traceable**.

## Protocol

- Calibration: 2018-supervised calibration (2018 H2 real leak labels)
- Test: 2019 hold-out (single-shot status unverified; 19 real leaks)
- Test set: 19 leaks (9 abrupt, 10 incipient)
- Candidate pipes: 905
- **Single-shot status:** UNVERIFIED. Artifacts contain no timestamped freeze/evaluation log. The 2019 test is valid only if the model and thresholds were frozen before 2019 was scored.

## Key results

### Detection (Dual-Channel, 2018-supervised)

| Metric | Value | 95% CI | n |
|---|---|---|---|
| Recall @6h | 10.5% (2/19) | 2.9%–31.4% | 19 |
| Recall @24h | 36.8% (7/19) | 19.1%–59.0% | 19 |
| Recall @7d | 94.7% (18/19) | 75.4%–99.1% | 19 |
| Precision @24h | 12.3% (7/57) | 6.1%–23.2% | 57 |
| Precision @7d | 31.6% (18/57) | 21.0%–44.5% | 57 |
| Median detection delay | 53.8 h | bootstrap 17.1–99.7 h | 18 |
| Delay IQR / P90 / max | 17.0–104.9 / 145.8 / 162.5 h | — | 18 |

> **Read this first:** 94.7% is recall *within 7 days*, not a fast-detection claim. Within 24 hours the same detector recovers only 36.8% of the 19 real leaks.

Across the 9 threshold pairs considered during 2018 H2 calibration, 2019 recall@24h ranges **15.8%–47.4%** and recall@7d ranges **79.0%–100.0%**. This is threshold-selection sensitivity, not a confidence interval.

#### Alarm cooldown / operating modes

| Cooldown | Alarms | Recall @6h | Recall @24h | Random @24h | Excess | p | Precision @7d | Median delay |
|---|---|---|---|---|---|---|---|---|
| 6 h | 307 | 31.6% | 68.4% | 60.1% | +8.3 pp | 0.306 | 5.9% | 14.8 h |
| 12 h | 230 | 31.6% | 68.4% | 49.8% | +18.6 pp | 0.090 | 7.8% | 14.8 h |
| 24 h (fast) | 179 | 26.3% | 63.2% | 41.7% | +21.5 pp | 0.023 | 10.1% | 16.4 h |
| 48 h | 117 | 15.8% | 47.4% | 29.9% | +17.5 pp | 0.020 | 15.4% | 25.5 h |
| 72 h | 84 | 10.5% | 42.1% | 22.5% | +19.6 pp | 0.013 | 21.4% | 31.5 h |
| 120 h (baseline) | 57 | 10.5% | 36.8% | 15.8% | +21.0 pp | 0.017 | 31.6% | 53.8 h |
| 168 h | 45 | 15.8% | 31.6% | 12.7% | +18.9 pp | 0.007 | 42.2% | 52.9 h |

> Cooldown is **post-processing**, not a model retrain, and it is **not selected on 2018 labels**: 2018 H2 has only two new leaks and both are detected later than 24 h at every cooldown. The 24 h fast mode raises recall@24h from 36.8% to 63.2% and cuts median delay from 53.8 h to 16.4 h, but precision@7d drops from 31.6% to 10.1%.

> **Random-alarm control:** the *Random @24h* column is the mean recall of 300 uniformly random alarm sets with the same alarm count and the same matching rule. A large part of the fast-mode gain is simply raising ~3x more alarms: excess over random ranges from ~+8 to +21 pp and is only clearly significant at the longer cooldowns (at 24 h p=0.023; at 6 h p=0.306, not significant). The full front is the honest deliverable; no single cooldown is claimed to be universally best.

### Localization: saved models vs stronger baselines

| Method | Median | 95% bootstrap CI | Mean | P90 | Max |
|---|---|---|---|---|---|
| Nearest pressure sensor (oracle) | 127.9 m | 77.0–155.4 m | 131.7 m | — | — |
| Graph-nearest sensor (oracle) | 155.4 m | 87.4–209.0 m | 166.0 m | — | — |
| Unified ensemble @6h | 396.8 m | 215.3–835.1 m | 598.7 m | 1400.3 m | 1688.1 m |
| MultiScaleSTGCN_V2 @6h | 523.7 m | 372.4–934.2 m | 799.3 m | 1781.8 m | 1877.0 m |
| Legacy V2 Best-Top5 | 524.4 m | 378.2–926.3 m | 754.3 m | 1557.2 m | 1945.6 m |
| Top-10 pressure-drop centroid @24h | 572.0 m | 353.8–1117.1 m | 768.3 m | — | — |
| Legacy V2 Top-1 | 586.7 m | 413.7–907.3 m | 788.8 m | 1554.9 m | 2000.5 m |
| MultiScaleSTGCN_V2 @24h | 590.5 m | 302.5–1236.7 m | 761.2 m | 1489.1 m | 1763.1 m |
| Top-10 pressure-drop centroid @6h | 649.2 m | 377.9–858.6 m | 740.3 m | — | — |
| Global sensor centroid | 691.6 m | 549.5–1056.5 m | 821.7 m | — | — |
| Top-5 pressure-drop centroid @6h | 751.4 m | 259.7–850.3 m | 738.5 m | — | — |
| Top-5 pressure-drop centroid @24h | 756.7 m | 455.9–1171.0 m | 850.1 m | — | — |
| Top-1 pressure-drop centroid @24h | 807.1 m | 440.2–1689.5 m | 1082.5 m | — | — |
| Top-1 pressure-drop centroid @6h | 868.5 m | 307.8–1248.5 m | 931.5 m | — | — |
| Top-3 pressure-drop centroid @24h | 895.3 m | 503.5–1748.5 m | 1151.9 m | — | — |
| Top-3 pressure-drop centroid @6h | 895.3 m | 460.9–1132.2 m | 881.3 m | — | — |
| Random candidate (exact) | 925.8 m | 855.7–1109.2 m | 1078.0 m | — | — |
| Random subset n=905 | 925.8 m | 925.8–925.8 m | — | — | — |
| Random subset n=226 | 937.8 m | 899.4–984.1 m | — | — | — |

> **Provenance gap:** the Unified and MultiScaleSTGCN_V2 localization reports (`unified_2019_report.csv`, `v2_stgcn_2019_report.csv`) have no generator script in the repository, so they cannot be re-derived here. The `MultiScaleSTGCN_V2 (artifact)` delay row comes from an older untraceable run and must not be cited alongside the recomputed detectors. Baselines marked **oracle-timed** use the true leak start time (`t_eval = startTime + horizon`) and are therefore not deployable as written.

### Loss estimator (reproducible night-flow model, flow-only headline)

- Model: **Night-flow Huber (flow)** — p227 + p235 + PUMP_1
- Selection: features frozen on 2018 H2 MAE; single 2019 evaluation; 2019 labels not used for fit or selection (H2 MAE **4.29 m³/h**; expanding-CV MAE with ≥6-month history **3.60 m³/h**). Calendar features are excluded from selection under a disclosed post-hoc protocol amendment.
- Actual 2019 leakage: **653,942 m³/year**
- Predicted 2019 leakage: **529,998 m³/year**
- Annual error: **18.95%**
- Daily bias (pred − actual): **-14.81 m³/h**, 95% CI -16.25 to -13.45 (negative = under-predicts leakage)
- Daily MAE: **17.13 m³/h**, 95% CI 16.07 to 18.23
- Loss ratio vs inflow: actual **29.76%**, predicted **24.12%**
- Inflow denominator: **2,197,225 m³/year**, defined as mean(p227 + p235) x 8760 (m3/year)

> **Correction (unit bug):** an earlier audit version divided leakage by the 82-column `2019_SCADA_Demands.csv`, which is smart-meter demand, not network inflow. That produced a physically impossible ~0.42% loss ratio. The ratio is now recomputed against reservoir/transmission inflow `p227 + p235`, giving the ~25-30% range above; the SCADA demands file is no longer used as a denominator.

> **Seasonal terms were tried and rejected.** `flow+season` scores a lower annual error (10.73%) than flow-only (18.95%), but non-seasonal 500-day and 730-day cycles match or beat it. BattLeDIM leakage accumulates monotonically inside each year, so day-of-year is a leak-age proxy, not seasonality. The seasonal model is kept only as a documented failed experiment.

Calendar placebo (all trained on 2018, evaluated on 2019):

| Model | H2 MAE (m³/h) | 2019 MAE (m³/h) | Annual error |
|---|---|---|---|
| flow | 4.29 | 17.13 | 18.95% |
| flow+cycle180 | 6.12 | 15.87 | 16.31% |
| flow+cycle250 | 7.42 | 16.80 | 18.43% |
| flow+cycle365 | 3.55 | 13.23 | 10.73% |
| flow+cycle500 | 9.16 | 12.82 | 9.41% |
| flow+cycle730 | 15.85 | 12.98 | 9.51% |
| season_only | 25.58 | 53.38 | 70.61% |
| constant_2018_mean | 7.79 | 49.77 | 65.59% |

### Demand data audit — why `SCADA_Demands` is not in the headline

- **Unit calibration:** `sum(SCADA_Demands) * 0.01` gives **176.0 m³/h** on average in 2019, matching inflow − leakage (**176.2 m³/h**) to a ratio of **0.99926**.
- **Fixed profile:** the 2018 and 2019 demand series correlate at **0.9999996** (5-minute). A real year-specific AMR signal would not be this close, so the file behaves like a synthetic demand pattern.
- **No leakage signal:** daily demand vs daily leakage correlation is **-0.0042** in 2019.
- **Feature test:** adding demand to the flow model changes 2018 H2 MAE by **+0.0022 m³/h** and 2019 MAE by **+0.0116 m³/h** — no gain. A demand-only model has a **69.30%** annual error.

| Estimator | Annual pred | Annual actual | Annual error | Daily MAE | Bias |
|---|---:|---:|---:|---:|---:|
| Full-day balance 2019 (**conditional/oracle**) | 655,089 | 653,942 | 0.18% | 12.42 | +0.13 |
| Full-day balance 2018 (**conditional/oracle**) | — | — | 0.46% | 11.94 | — |
| Night balance 2019 (**biased by tank refill**) | — | — | 5.52% | — | +4.16 |
| Night balance 2018 (**biased by tank refill**) | — | — | 63.95% | — | +16.43 |

> **Why the 0.18% full-day number is not the headline:** it is an accounting identity, `inflow − demand = leakage + storage change`, evaluated with simulator demand truth. It is an upper bound on what perfect demand metering would recover, not independent evidence that the loss model is wrong. The night version is worse because the tank refills at night: +4.16 m³/h in 2019 and +16.43 m³/h in 2018. 2019 has no level file, so the storage term cannot be applied to the headline year. The deployable flow-only model (MAE 17.13 m³/h) remains the headline.

Comparison with the legacy artifact and the original method:

| Estimator | Annual pred (m³) | Annual error | Bias (m³/h) | MAE (m³/h) |
|---|---|---|---|---|
| Legacy saved artifact (superseded) | 435,929 | 33.34% | -24.89 | 25.47 |
| Flow-only reproduction (HEADLINE) | 529,998 | 18.95% | -14.81 | 17.13 |
| Seasonal experiment (rejected) | 583,746 | 10.73% | — | 13.23 |

> The legacy CSV has **no writer in the repository** and its annual prediction (435,929 m³) does not match the documented flow-only method (529,998 m³). It is kept only for traceability. The old dashboard's 17.11 m³/h and 18.92% are reproducible as estimator errors of the flow-only method (17.13 / 18.95%), not as the saved artifact's metrics.

Selection caveat: the H2 validation window contains only the leaks that start in 2018 H2. The expanding-window CV column is therefore reported alongside it; the seasonal candidate is unstable when trained on only 3 months of history, which is a second reason it is not the headline.

Bias sensitivity diagnostic (±20% of observed bias; uses 2019 labels):

| Scenario | Assumed bias (m³/h) | Corrected annual loss (m³) | Ratio |
|---|---|---|---|
| annual gap x 0.8 | -11.32 | 629,153 | 28.634% |
| annual gap x 1.0 | -14.15 | 653,942 | 29.762% |
| annual gap x 1.2 | -16.98 | 678,731 | 30.890% |

## Dashboard claims that are NOT supported by saved artifacts

- Dual-Channel Tier-2 precision 83.3%-100%: no saved alarm set or artifact supports this range
- 0-1 false alarms/year: not traceable to any saved artifact; every operating mode produces >=45 alarms in 2019
- Localization median 549.8 m: not reproduced by any saved report
- Random baseline 965.2 m over ~226 pipes: candidate set is 905 pipes; reproduced random median is 925.8 m
- Annual loss 18.92% and MAE 17.11 m3/h: the saved CSV gives 25.47 m3/h and a 33.3% annual error; the 17.11/18.92 pair is reproducible only via the documented flow-only method (17.13 / 18.95%)

## How to reproduce

```powershell
py -3.12 src/results_audit.py
```

All per-metric rows (model, protocol, metric, value, CI, n, source, traceable) are in `outputs/audit/metrics.csv`.
