# AquaGuard AI — Limitations, Threats to Validity, and Honest Claims

This document is part of the fix for the review issues. It is intentionally
blunt: the project is a strong research prototype, not a certified operational
system. Every limitation below is tied to a concrete artifact or code path.

Machine-readable audit: `outputs/audit/results_manifest.json`
Human-readable audit: `outputs/audit/RESULTS_AUDIT.md`

---

## 1. The 2019 test set is very small

- 2019 has **19 new labelled leaks**: 9 abrupt and 10 incipient.
- One leak changes recall by **5.3 percentage points** (1/19).
- All 2019 recall/precision values therefore carry wide Wilson 95% CIs, e.g.:
  - Dual-Channel recall @7d = 18/19 = 94.7% [75.4%, 99.1%]
  - Dual-Channel recall @24h = 7/19 = 36.8% [19.1%, 59.0%]
  - Dual-Channel precision @7d = 18/57 = 31.6% [21.0%, 44.5%]
- The dashboard must never show these as point estimates without the CI and
  the numerator/denominator.

**Do not claim** "94.7% accurate detection" without saying *18/19 within 7 days*.

---

## 2. Calibration is supervised on 2018 H2 labels — it is not strict zero-oracle

- Thresholds for the Dual-Channel, Z-only, V2, onset, multi-scale, and unified
  pipelines are selected by maximizing F1 on **2018 H2 real leak labels**
  (`leaks_18_h2`).
- 2018 H2 contains only **2 labelled leaks** (`p654`, both incipient, starting
  2018-07-05, and `p810`, incipient, starting 2018-07-28). The other two 2018
  leaks started in H1.
- Selecting a threshold on 2 positive examples is extremely fragile. The audit
  therefore reports threshold-selection sensitivity:
  `outputs/audit/detection_threshold_sensitivity.csv`.
  Across the 9 candidate Dual-Channel threshold pairs, 2019 recall@24h ranges
  **15.8%–47.4%** and recall@7d ranges **79.0%–100%**. These are *not*
  confidence intervals; they show how much the operating point matters.
- Correct terminology: **"2018-supervised calibration; 2019 hold-out test."**
  The phrase "strict zero-oracle" is not accurate and is removed from the
  headline documentation.
- Additional temporal contamination: the four 2018 leaks (`p257`, `p427`,
  `p654`, `p810`) have `endTime = 2019-12-31` in `leakages_info.yalm`, so they
  remain active during 2019. They are excluded from the 19 test targets but
  remain in the 2019 SCADA pressures and leakage volumes. This can inflate
  false alarms and contaminate loss accounting. It is a real limitation of the
  benchmark split, not something the dashboard may hide.

---

## 3. The "single-shot blind test" is UNVERIFIED

- No timestamped log proves that the final model, thresholds, and code were
  frozen before 2019 was scored.
- If any model, feature, threshold, or post-processing choice was changed after
  looking at 2019 results, the 2019 test is no longer a valid blind test.
- The saved artifacts cannot establish single-shot status on their own.
- Therefore all documentation and the dashboard label the 2019 result as
  **"hold-out (single-shot status unverified)"**, not "blind test".
- Attestation template: `outputs/audit/BLIND_TEST_ATTESTATION.md`. It must be
  filled and signed by the author; an empty template is not evidence.

---

## 4. Synthetic-to-real gap

The augmentation pipeline is strong, but it is not an independent data source.

- Synthetic scenarios use the **same L-TOWN network**, the **same 33 SCADA
  sensor locations**, and the **same calibrated EPANET model** as the real
  evaluation.
- Configuration `augmentation/configs/realistic_v2.yaml` uses
  `demand_scale = 0.88` and emitter coefficients fitted to the real data
  (`Cd ≈ 0.744`).
- Reported realism residuals are approximately:
  - clean-week flow MAE ≈ **7 m³/h**
  - pressure MAE ≈ **0.12 m**
- These residuals are small, but they mean the synthetic distribution is
  anchored to the same hydraulic twin. Improvements on synthetic scenarios do
  not automatically transfer to a different utility, different network, or
  different sensor placement.
- The Kentucky `ky4.inp` / `ky10.inp` experiments are the only cross-network
  evidence and should be described as small-scale transfer tests, not proof of
  generalisation.

**Do not claim** "works on any water network" or "real-world validated"
without an external utility pilot.

---

## 5. Localization is still coarse and heavy-tailed

Audited top-1 localization error on 2019 (19 leaks):

| Method | Median | 95% bootstrap CI | P90 | Max | Notes |
|---|---:|---:|---:|---:|---|
| Unified ensemble @6h | 396.8 m | 215.3–835.1 m | 1400.3 m | 1688.1 m | best saved model |
| MultiScaleSTGCN_V2 @6h | 523.7 m | 372.4–934.2 m | 1781.8 m | 1877.0 m | saved report |
| MultiScaleSTGCN_V2 @24h | 590.5 m | 302.5–1236.7 m | 1489.1 m | 1763.1 m | saved report |
| Legacy V2 Top-1 | 586.7 m | 413.7–907.3 m | 1554.9 m | 2000.5 m | artifact provenance gap |
| Legacy V2 Best-Top5 | 524.4 m | 378.2–926.3 m | 1557.2 m | 1945.6 m | artifact provenance gap |
| **Nearest sensor (oracle)** | **127.9 m** | 77.0–155.4 m | — | — | lower bound using true pipe |
| **Graph-nearest sensor (oracle)** | **155.4 m** | 87.4–209.0 m | — | — | lower bound using true pipe |
| Top-10 pressure-drop centroid @24h | 572.0 m | 353.8–1117.1 m | — | — | oracle-timed baseline |
| Top-5 pressure-drop centroid @6h | 751.4 m | 259.7–850.3 m | — | — | oracle-timed baseline |
| Global sensor centroid | 691.6 m | 549.5–1056.5 m | — | — | constant prediction |
| Random candidate (905 pipes) | 925.8 m | 855.7–1109.2 m | — | — | reference |

Interpretation:

- The model beats naive/random baselines, but it is **3–5× worse than the
  nearest-sensor oracle lower bound**.
- **Not significantly better than simple baselines.** The Unified ensemble
  (396.8 m, CI 215–835) overlaps the global-centroid (691.6 m, CI 550–1057) and
  Top-10 drop-centroid (572 m) confidence intervals, so a single fixed location
  is not statistically distinguishable from the model on 19 leaks.
- The baselines previously called "deployable" are **oracle-timed**: they use
  `t_eval = startTime + horizon`, i.e. the true leak start time. They are lower
  bounds / diagnostics, not deployable detectors.
- A median error of ~400 m is still a large search area for a field crew.
- The tail matters: at least 10% of cases exceed 1400 m, and the worst case is
  ~1.7 km. Reporting only the median is misleading.
- The Unified/V2 saved reports have **no generator script in this repository**,
  so their numbers cannot be re-derived here. The dashboard's old "549.8 m" and
  "965.2 m over ~226 pipes" are not reproducible; the candidate set in
  `sensitivity_matrix_peak.pkl` has **905 pipes**, and the recomputed random
  median is **925.8 m**.

---

## 6. The loss estimator is a re-derived model, and the loss-ratio denominator was wrong

The saved `outputs/2019_leak_volume_estimation.csv` has **no writer anywhere in
the repository**, and its annual prediction does not match any documented
method. It is retained only for traceability and is **superseded** by
`src/loss_estimator.py`, which re-derives leakage from raw SCADA flows.

### 6a. The reproducible model (flow-only headline)

- Target: night-window (01:00–04:00) daily mean leakage rate from
  `2019_Leakages.csv`; annual volume = `sum(daily_rate) × 24`.
- Features: the 3 flow-channel residuals (`p227`, `p235`, `PUMP_1`).
- Model family: `sklearn.linear_model.HuberRegressor` (same family as the
  original pipeline), with a large iteration budget; convergence is recorded.
- **Selection never uses 2019 labels:** physically motivated candidates are
  fitted on 2018 H1 and scored by 2018 H2 daily MAE. Only the selected candidate
  is refitted on all of 2018 and evaluated once on 2019.
- **Disclosed post-hoc protocol amendment:** the original pre-registered rule
  (lowest H2 MAE) selected `flow+season`. It was rejected after a placebo test
  (below). Only physical models (`flow`, `flow+pressure_mean`) are now eligible.

| Candidate | 2018 H2 MAE | Min-6-month CV MAE | 2019 MAE | Annual error |
|---|---:|---:|---:|---:|
| **flow (HEADLINE)** | **4.29 m³/h** | **3.60 m³/h** | **17.13 m³/h** | **18.95%** |
| flow+pressure_mean | 4.41 m³/h | 3.66 m³/h | 17.11 m³/h | 18.92% |
| flow+season (rejected) | 3.55 m³/h | 3.29 m³/h | 13.23 m³/h | 10.73% |
| flow+pressure_mean+season (rejected) | 3.60 m³/h | 3.35 m³/h | 12.60 m³/h | 9.57% |

Selected model on 2019: bias **−14.81 m³/h** [−16.25, −13.45], MAE **17.13 m³/h**
[16.07, 18.23], RMSE **20.11 m³/h**, annual predicted **529,998 m³** vs actual
**653,942 m³** (18.95% error).

### 6b. Seasonal terms were tested and rejected

The `flow+season` model scores a lower annual error, but a placebo over cycle
lengths shows the gain is not seasonality:

| Model | 2018 H2 MAE | 2019 MAE | Annual error |
|---|---:|---:|---:|
| flow | 4.29 | 17.13 | 18.95% |
| flow+cycle180 | 6.12 | 15.87 | 16.31% |
| flow+cycle250 | 7.42 | 16.80 | 18.43% |
| flow+cycle365 (= season) | 3.55 | 13.23 | 10.73% |
| flow+cycle500 | 9.16 | 12.82 | **9.41%** |
| flow+cycle730 | 15.85 | 12.98 | **9.51%** |
| season only | 25.58 | 53.38 | 70.61% |
| constant (2018 mean) | — | 49.77 | 65.59% |

Non-seasonal 500-day and 730-day cycles **match or beat** the 365-day terms on
2019, while being far worse on the 2018 H2 selection window. BattLeDIM leakage
accumulates monotonically inside each calendar year, so day-of-year is a
**leak-age proxy**, not seasonality. In a real network, leaks do not follow the
calendar, so this term would be harmful. The seasonal model is kept only as a
documented failed experiment in `outputs/audit/loss_estimator_placebo.csv`.

### 6c. Loss ratio: the denominator unit bug

An earlier audit version divided leakage by `2019_SCADA_Demands.csv`. That file
contains **82 smart-meter demand columns**, not network inflow; its row-sum mean
is ~17,604 (impossible for a network whose inflow is ~251 m³/h). The resulting
**~0.42%** loss ratio was physically impossible.

Correct denominator: reservoir/transmission inflow `p227 + p235` in
`2019_SCADA_Flows.csv`, mean **250.8 m³/h** → **2,197,225 m³/year**.

| Quantity | Value |
|---|---:|
| Actual annual leakage | 653,942 m³ |
| Actual loss ratio | **29.76%** of inflow |
| Flow-only predicted leakage | 529,998 m³ |
| Predicted loss ratio | **24.12%** of inflow |
| Ratio if `PUMP_1` is also counted as inflow | 26.20% |

A contract test now recomputes this ratio directly from the flows so the unit
bug cannot silently return.

### 6c-bis. Demand data audit: why `SCADA_Demands` is not a headline input

`src/demand_audit.py` tests whether the 82-column demand files can improve the
loss figures. The answer is **no** for the model feature and **only
conditionally** for a water balance.

- **Unit scale is validated:** `sum(SCADA_Demands) × 0.01` gives **176.0 m³/h**
  in 2019, matching mean inflow − leakage (**176.2 m³/h**) to a ratio of
  **0.99926**. Raw units are therefore consistent with 0.01 m³/h per file unit.
- **The profile is fixed:** 2018 and 2019 demands correlate at **0.9999996**
  (5-minute). A genuine year-specific AMR signal would not be this close; the
  file behaves like a synthetic demand pattern.
- **No leakage signal:** daily demand vs daily leakage correlation is
  **−0.004** in 2019 and **+0.083** in 2018.
- **Feature test:** adding demand to the flow model changes 2018 H2 MAE by
  **+0.002 m³/h** and 2019 MAE by **+0.012 m³/h** (i.e. no gain). A demand-only
  model has a **69.30%** annual error.
- **Full-day balance:** `inflow − demand` gives **655,089 m³** vs 653,942 m³
  actual (**0.18%** error) and daily MAE 12.42 m³/h. This is **not** independent
  evidence: it is the accounting identity `inflow − demand = leakage + storage
  change` evaluated with simulator demand truth. It is reported only as a
  **conditional/oracle upper bound**.
- **Night balance is biased:** the same subtraction on 01:00–04:00 gives
  **696,164 m³** vs 659,761 m³ (**5.52%** error) because the tank refills at
  night; the daily night-mean bias is **+4.16 m³/h** in 2019 and **+16.43 m³/h**
  in 2018. 2018 tank levels confirm storage matters (5-minute residual improves
  from 45.59 to 32.40 m³/h when `dV/dt` is included), but **2019 has no level
  file**, so the night balance cannot be corrected for the headline year.

**Decision encoded in the artifacts:** the deployable headline stays
**flow-only**; `SCADA_Demands` is neither a model feature nor a loss-ratio
denominator. The conditional balance is kept for transparency in
`outputs/audit/demand_audit.csv`, `demand_balance_daily.csv`, and
`demand_candidates.csv`.

### 6d. What the old numbers actually were

| Estimator | Annual pred (m³) | Annual error | Bias (m³/h) | MAE (m³/h) |
|---|---:|---:|---:|---:|
| Legacy saved artifact | 435,929 | 33.34% | −24.89 | 25.47 |
| **Flow-only (HEADLINE)** | **529,998** | **18.95%** | **−14.81** | **17.13** |
| Seasonal experiment (rejected) | 583,746 | 10.73% | −8.68 | 13.23 |

- The old dashboard's **18.92%** and **17.11 m³/h** are reproducible only as the
  estimator error of the documented **flow-only** method (18.95% / 17.13 m³/h).
  They are **not** the metrics of the saved CSV (which gives 33.3% / 25.47).
- The old **0.28% predicted / 0.42% actual** loss ratios were both wrong; the
  corrected values are **24.12% / 29.76%**.

### 6e. Caveats that still apply

- **Selection window is small:** 2018 H2 contains only the leaks that start in
  that half-year, so H2 MAE is a noisy selector. The expanding-window CV column
  is reported alongside it.
- **Annual convention:** the night rate is assumed representative of the whole
  day, and the night-window ground truth sums to ~659.8k m³ vs the full-day
  653,942 m³. This ~5.8k m³ convention gap is part of the reported annual error.
- **Known negative bias:** flow-only under-predicts by ~14.8 m³/h on 2019.
- **±20% annual-gap sensitivity** (diagnostic, uses 2019 labels):

| Scenario | Assumed bias (m³/h) | Corrected annual loss (m³) | Ratio |
|---|---:|---:|---:|
| annual gap × 0.8 | −11.32 | 629,153 | 28.63% |
| annual gap × 1.0 | −14.15 | 653,942 | 29.76% |
| annual gap × 1.2 | −16.98 | 678,731 | 30.89% |

- A bias correction estimated on the same year is circular: subtracting the
  observed mean residual reproduces the ground truth by construction. Any such
  correction is a **diagnostic, not a deployable zero-oracle adjustment**.

---

## 6f. Detection cooldown is a reported trade-off, not a tuned optimum

- Alarm cooldown (refractory period) is **post-processing** on the alarm stream;
  it does not retrain the detector.
- It **cannot be selected on 2018 labels:** 2018 H2 has only 2 new leaks and both
  are detected later than 24 h at every cooldown tested (6–168 h).
- The audit therefore publishes the full Pareto front in
  `outputs/audit/detection_operating_modes.csv`:
  - **Baseline (120 h):** 57 alarms, recall@24h 36.8%, precision@7d 31.6%,
    median delay 53.8 h.
  - **Fast mode (24 h):** 179 alarms, recall@24h 63.2%, precision@7d 10.1%,
    median delay 16.4 h.
  - At 6 h: 307 alarms, recall@24h 68.4%, precision@7d 5.9%.
- **Much of the gain is alarm volume, not detector skill.** Uniformly random
  alarms with the same count (300 trials, seed 42) reach recall@24h of
  60.1/49.8/41.7/29.9/22.5/15.8/12.7% for cooldowns 6/12/24/48/72/120/168 h.
  The observed-vs-random excess is roughly **+8 to +21 pp** and is only
  marginal at 24 h (p ≈ 0.02–0.09 depending on the random draw); at 6 h it is
  not significant. The exact values are in the operating-modes CSV and are
  plotted in the dashboard next to the observed curve.
- The 24 h mode is labelled a **"fast-response candidate"**, not "the best
  setting". Choosing it trades precision (31.6% → 10.1%) and operator workload
  (57 → 179 alarms) for speed. The dashboard must show the random control, not
  just the recall gain.

---

## 7. The dashboard's old claims that are not traceable

The following values existed only in `app.py` and had no saved artifact:

- "Tier-2 precision 83.3%–100%" and "0–1 false alarms/year"
- "Localization median 549.8 m"
- "Random 965.2 m over ~226 pipes"
- "Annual loss 18.92%" and "MAE 17.11 m³/h"

They are removed or replaced by audited values with CIs. The only precision
value that can be recomputed is the Dual-Channel 7-day precision:
18 TP / 57 alarms = **31.6%** [21.0%, 44.5%]. The 18.92% / 17.11 m³/h pair is
reproducible only as the estimator error of the documented **flow-only**
method (18.95% / 17.13 m³/h); it is not the metric of the saved legacy CSV
(33.3% / 25.47 m³/h). If a different operating point is intended, its alarm list
must be saved and audited first.

---

## 8. The MultiScaleSTGCN_V2 saved artifact has a provenance gap

`outputs/2019_v2_results.csv` reports 19/19 detected, median parsed delay
**2.5 h**, max **18.58 h** — dramatically faster than the Dual-Channel
detector. However:

- No current script writes this file (only readers exist in
  `train_onset_detector.py`).
- The alarm list and threshold are not saved, so precision cannot be
  recomputed.
- The calibration protocol and evaluation timestamp are not recorded.
- The same gap applies to `unified_2019_report.csv` and
  `v2_stgcn_2019_report.csv`: their generator scripts are absent, so the
  localization numbers cannot be re-derived here.
- The `MultiScaleSTGCN_V2 (artifact)` row in `delay_distribution.csv`
  (median 2.5 h, n=19) is from an older untraceable run and **must not be cited
  alongside the recomputed detectors**.

This artifact is shown in the audit table as **reported**, with
`traceable=true` only for the delay values it contains, but it is **not** used
as the headline operating point. A claim of 100% recall within 24 h requires a
reproducible alarm list, threshold, and freeze timestamp.

---

## 9. Menofia data provenance is undocumented

- `raw_data_menofia/*.xlsx` timestamps span **2026-01-07 to 2026-12-07**
  (the "OLD" station file ends 2026-07-07).
- `outputs/menofia_dashboard.json` is generated from those Excel files by
  `src/prepare_dashboard_data.py`; it is not an independent source.
- There is no source letter, export log, utility name, meter ID, or retrieval
  date documented in the repository.
- Until provenance is confirmed, the dashboard must label the Menofia tab as
  **"case-study data — provenance pending verification"**, not "real SCADA".
- The `suspect` flag is a simple heuristic (flow > μ+1.5σ and pressure <
  μ−1.5σ while the pump is active). It is an anomaly indicator, not a
  validated leak detector.

---

## 10. Reproducibility / engineering gaps (not fixed by the audit layer)

- **No pre-existing change history.** The work was done outside version control.
  The repository starts from the audited snapshot; earlier iterations cannot be
  reconstructed from Git.
- Absolute Windows paths (`D:/New folder (2)/...`) were removed from the
  reproducible scripts and configs; all paths now resolve relative to the repo
  root. Raw-data scripts still expect the BattLeDIM CSVs in
  `BattLeDIM-master/` (not committed; see README **Data**).
- `requirements.txt` was incomplete; it now includes `torch`, `pyarrow`,
  `PyYAML`, and `pytest`. `tests/test_audit_contract.py` guards the reporting
  contract (19 tests, including a direct loss/inflow ratio recomputation and a
demand-audit contract), but
  there is no end-to-end training test.
- `augmentation/outputs/realistic_v2/AUDIT_REPORT.json` was referenced in
  documentation but is absent; regenerate it before claiming the dataset audit
  was run.
- The audit script itself is deterministic (seed 42, 5000 bootstrap resamples)
  but depends on saved model/report artifacts whose training runs are not
  fully versioned.

---

## Bottom line

The defensible claims are:

1. On 19 real 2019 leaks, the Dual-Channel detector found **18/19 within 7
   days** but only **7/19 within 24 hours**; median delay was **53.8 h** with a
   long tail to **162.5 h**. A **24 h fast mode** raises 24 h recall to
   **12/19 (63.2%)** and cuts median delay to **16.4 h**, at the cost of
   precision falling from **31.6% to 10.1%** and alarms rising from 57 to 179.
   Random alarms with the same count already reach **41.7%**, so the excess over
   chance is only **+21.5 pp** (p ≈ 0.023).
2. The unified localizer's median top-1 error is **396.8 m** [215.3, 835.1],
   with a P90 of **1400 m**. It beats random (~926 m) but its CI overlaps simple
   global-centroid/Top-10 baselines, and it is far from the nearest-sensor
   oracle (~128 m). The saved Unified/V2 reports have no generator script here.
3. The re-derived night-flow loss model is **flow-only** (the seasonal variant
   was tested and rejected as a calendar/leak-age artifact). It predicts
   **529,998 m³/year** vs **653,942 m³** actual (**18.95%** error), with daily
   bias **−14.81 m³/h** and MAE **17.13 m³/h**. The actual loss ratio against
   reservoir inflow (`p227+p235`, 2,197,225 m³/yr) is **29.76%**; the predicted
   ratio is **24.12%**. The legacy artifact (33.3% error) is superseded, and the
   old 18.92% headline is not supported by it — only by flow-only.
4. Calibration is **2018-supervised**, the 2019 test is a **hold-out**, and its
   **single-shot status is unverified**. The synthetic-to-real gap and the
   Menofia provenance gap remain open.

Anything stronger than this requires new artifacts: a saved alarm list with
thresholds and timestamps, a frozen model hash, an independent utility pilot,
and documented data provenance.
