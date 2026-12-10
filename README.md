# AquaGuard AI — Smart Water Leak Detection & Localization

Graduation project combining an **EPANET/WNTR digital twin**, **physics-based
data augmentation**, and **spatio-temporal graph neural networks (ST-GCN)** for
leak detection and localization on the BattLeDIM L-TOWN network.

> **Status:** research prototype. It is **not** a certified operational system.
> Read [`LIMITATIONS.md`](LIMITATIONS.md) before quoting any number, and use
> the audited artifacts in `outputs/audit/` rather than old dashboard text.

---

## Audited results at a glance

All values below are recomputed from saved artifacts by
`src/results_audit.py`. Proportions use Wilson 95% CIs; continuous metrics use
percentile bootstrap CIs (5000 resamples, seed 42).

| Model / protocol | Metric | Value | 95% CI | Source |
|---|---|---:|---:|---|
| Dual-Channel, 2018-supervised | Recall @6h | 10.5% (2/19) | 2.9%–31.4% | rederived |
| Dual-Channel, 2018-supervised | Recall @24h | 36.8% (7/19) | 19.1%–59.0% | rederived |
| Dual-Channel, 2018-supervised | Recall @7d | 94.7% (18/19) | 75.4%–99.1% | rederived |
| Dual-Channel, 2018-supervised | Precision @7d | 31.6% (18/57) | 21.0%–44.5% | rederived |
| Dual-Channel, 2018-supervised | Median detection delay | 53.8 h | boot 17.1–99.7 h | `outputs/audit/detection_delay.csv` |
| Dual-Channel, 2018-supervised | Delay IQR / P90 / max | 17.0–104.9 / 145.8 / 162.5 h | — | same |
| Dual-Channel, **fast mode** (24 h cooldown) | Recall @24h | 63.2% (12/19) | 41.0%–80.9% | `outputs/audit/detection_operating_modes.csv` |
| Dual-Channel, fast mode | Median delay | 16.4 h | P90 53.3 h | same |
| Dual-Channel, fast mode | Precision @7d (cost) | 10.1% (18/179) | — | same |
| **Random-alarm control** (fast mode, same alarm count) | Recall @24h | 41.7% | 300 trials | same |
| **Excess over random** (fast mode) | Recall @24h | +21.5 pp | p = 0.023 | same |
| Z-only slow, 2018-supervised | Recall @7d | 78.9% (15/19) | 56.7%–91.5% | rederived |
| Z-only slow, 2018-supervised | Precision @7d | 32.6% (15/46) | 20.9%–47.0% | rederived |
| Unified ensemble @6h | Localization median | 396.8 m | 215.3–835.1 m | `outputs/unified_2019_report.csv` |
| Unified ensemble @6h | Localization P90 / max | 1400.3 / 1688.1 m | — | same |
| Nearest pressure sensor (oracle lower bound) | Localization median | 127.9 m | 77.0–155.4 m | rederived |
| Graph-nearest sensor (oracle lower bound) | Localization median | 155.4 m | 87.4–209.0 m | rederived |
| Top-5 pressure-drop centroid @6h (oracle-timed) | Localization median | 751.4 m | 259.7–850.3 m | rederived |
| Random candidate (905 pipes) | Localization median | 925.8 m | 855.7–1109.2 m | rederived |
| **Night-flow Huber (`flow`), flow-only HEADLINE** | Annual predicted / actual | 529,998 / 653,942 m³ | 18.95% error | `outputs/audit/loss_estimator_2019.csv` |
| Night-flow Huber (`flow`) | Daily bias / MAE | −14.81 / 17.13 m³/h | [−16.25, −13.45] / [16.07, 18.23] | same |
| Night-flow Huber (`flow`) | Loss ratio vs inflow (actual / predicted) | 29.76% / 24.12% | inflow 2,197,225 m³/yr | same |
| Seasonal experiment (`flow+season`, **rejected**) | Annual predicted / actual | 583,746 / 653,942 m³ | 10.73% error | `outputs/audit/loss_estimator_placebo.csv` |
| Legacy saved artifact (superseded) | Annual predicted / actual | 435,929 / 653,942 m³ | 33.34% error | `outputs/2019_leak_volume_estimation.csv` |

**The honest headline is not "94.7%".** It is:

> The Dual-Channel detector found **18/19 real 2019 leaks within 7 days**, but
> only **7/19 within 24 hours**; the median detection delay was **53.8 hours**
> (IQR 17.0–104.9 h, max 162.5 h). A **24 h fast-response mode** lifts detection
> to **12/19 within 24 hours** at median delay **16.4 h**, but precision drops
> from **31.6% to 10.1%**. Much of that recall gain is simply raising ~3× more
> alarms: uniformly random alarms with the same count reach **41.7%**, so the
> excess over chance is only **+21.5 pp** (p = 0.023). The full Pareto front and
> the random control are reported, not a single tuned setting. Localization
> median error was **396.8 m** with a long tail (P90 1400 m), far above the
> nearest-sensor oracle (~128 m); a simple global-centroid baseline is not
> significantly worse (95% CIs overlap). The re-derived **flow-only** night-flow
> loss model predicts **529,998 m³/year** vs **653,942 m³** actual
> (**18.95%** annual error), with a known negative bias (−14.8 m³/h). Against
> reservoir inflow (**2,197,225 m³/year**, `p227 + p235`) the true loss ratio is
> **29.76%**; the predicted ratio is **24.12%**.

**Corrections in this revision (from an external review, independently verified):**

1. **Loss-ratio unit bug fixed.** An earlier audit divided leakage by the
   82-column `2019_SCADA_Demands.csv` (smart-meter demand, not network inflow),
   producing a non-physical ~0.42%. The denominator is now reservoir inflow
   `p227 + p235`; the real ratio is ~29.8%. A contract test now recomputes the
   ratio directly from the flows.
2. **Seasonal loss feature rejected.** `flow+season` looked better (10.73% vs
   18.95%), but a placebo test showed non-seasonal 500-day and 730-day cycles
   match or beat it. BattLeDIM leakage accumulates within each year, so
   day-of-year is a leak-age proxy. The headline reverts to flow-only; the
   seasonal model is kept as a documented failed experiment.
3. **Fast-mode recall is mostly alarm volume.** The cooldown Pareto front is now
   shown next to a same-count random-alarm baseline (300 trials, seed 42).
4. **Localization baselines renamed** from "deployable" to **oracle-timed**,
   because they use the true leak start time. The Unified/V2 reports have no
   generator script in the repo (provenance gap) and are not cited as if they
   were reproducible.
5. **`SCADA_Demands` audited, not adopted.** `sum(demands) * 0.01` matches
   inflow − leakage to 0.07%, so the unit scale is right, but the 2018 and 2019
   demand profiles correlate at **0.9999996** (a fixed synthetic pattern), and
   daily demand is uncorrelated with daily leakage (r = −0.004 in 2019). Adding
   demand to the flow model changes 2018 H2 MAE by **+0.002 m³/h** and 2019 MAE
   by **+0.012 m³/h** — no gain. A full-day `inflow − demand` balance reaches
   **0.18%** annual error, but it is an accounting identity using demand truth,
   so it is reported only as a **conditional/oracle upper bound**. The night
   version is biased high by tank refilling (+4.16 m³/h in 2019, +16.43 m³/h in
   2018), and 2019 has no level file to remove storage. The headline stays
   flow-only; demands are neither a model feature nor a loss-ratio denominator.
   See `outputs/audit/demand_audit.csv` and `src/demand_audit.py`.


The old dashboard claims "Tier-2 precision 83.3–100%", "0–1 false alarms/year",
"549.8 m", "965.2 m over ~226 pipes", "18.92%", and "17.11 m³/h" are **not
traceable to saved artifacts** and have been removed. The 18.92% / 17.11 pair is
reproducible only as an estimator error of the documented *flow-only* method
(18.95% / 17.13 m³/h), not as the saved CSV's metrics. See
`outputs/audit/RESULTS_AUDIT.md` for the full audit.

---

## Demand audit (deliberately kept out of the headline)

`src/demand_audit.py` documents why the 82-column `SCADA_Demands` files are
**not** a model input and **not** the loss-ratio denominator. It is kept in the
repository so the question "why didn't you use the demand data?" has a
traceable answer instead of a hand-wave.

- The unit scale is validated: `sum(demands) × 0.01` = 176.0 m³/h vs
  inflow − leakage = 176.2 m³/h (ratio 0.99926).
- The profile is fixed: 2018 and 2019 demands correlate at 0.9999996, and daily
  demand is uncorrelated with daily leakage (r = −0.004 in 2019).
- Adding demand to the flow model changes 2018 H2 MAE by +0.002 m³/h and 2019
  MAE by +0.012 m³/h — no gain.
- A full-day `inflow − demand` balance reaches 0.18% annual error
  (655,089 vs 653,942 m³), but it is an accounting identity using demand truth;
  it is a **conditional/oracle upper bound**, not a deployable model. The night
  version is biased high by tank refilling (+4.16 m³/h in 2019, +16.43 m³/h in
  2018), and 2019 has no level file.

Artifacts: `outputs/audit/demand_audit.csv`, `demand_audit.json`,
`demand_balance_daily.csv`, `demand_candidates.csv`. Full discussion in
[`LIMITATIONS.md`](LIMITATIONS.md) §6c-bis.

---

## Evaluation protocol (and its caveats)

- **2018 H1:** train / fit the hydraulic residual model, MNF, and sensitivity
  matrices.
- **2018 H2:** select thresholds using the 2 real leak labels available in that
  half-year. This is **2018-supervised calibration**, not strict zero-oracle.
- **2019:** hold-out test on 19 real leaks (9 abrupt, 10 incipient). Its
  **single-shot status is unverified** because the repository contains no
  timestamped freeze/evaluation log. See
  `outputs/audit/BLIND_TEST_ATTESTATION.md`.
- The four 2018 leaks remain active through 2019 in `leakages_info.yalm`; they
  are not counted as 2019 targets but remain in the SCADA data and loss
  accounting.

Synthetic scenarios use the same L-TOWN network, the same 33 sensor locations,
and the same calibrated EPANET model (`demand_scale = 0.88`). They are useful
for training but are not independent real-world evidence. See
[`LIMITATIONS.md`](LIMITATIONS.md) for the full synthetic-to-real discussion.

---

## Project structure

- `src/train_onset_detector.py` — Onset ST-GCN (detection).
- `src/train_multiscale_localizer.py` — Multi-scale (6h + 72h) ST-GCN localizer.
- `src/train_v2_stgcn.py` — MultiScaleSTGCN_V2 detection + localization.
- `src/final_pipeline.py` — residual construction, Z-only detector, evaluation.
- `src/baseline_dual_channel.py` — Dual-Channel Z-score + PyTorch autoencoder.
- `src/unified_pipeline.py` — two-stage ensemble + bridge guardrail.
- `src/eval_v2_fusion.py` — fast V2 fusion evaluation.
- `src/results_audit.py` — **audit/reporting layer** (all numbers above).
- `src/loss_estimator.py` — reproducible night-flow loss model (candidate
  selection on 2018 H2, single 2019 evaluation).
- `src/demand_audit.py` — SCADA-demand audit (unit calibration, year invariance,
  water balance, storage term, feature test).
- `src/build_digital_twin.py` — EPANET/WNTR nominal baseline + sensitivity.
- `src/kentucky_benchmark.py` — small cross-network transfer test.
- `src/menofia_case_study.py` — Menofia pumping-station case study.
- `src/prepare_dashboard_data.py` & `app.py` — dashboard data prep + Streamlit.
- `augmentation/` — physics-based scenario generator and configs.
  Its generated scenario outputs (`augmentation/outputs/`, ~280 MB) are **not**
  committed; they are regenerable.
- `BattLeDIM-master/` — only the small static network files (`L-TOWN.inp`,
  `leakages_info.yalm`, upstream `README`/`LICENSE`) are committed. The large
  SCADA CSVs are downloaded separately (see **Data** below).
- `raw_data_menofia/` — Excel exports (provenance pending; kept local, not
  committed).
- `outputs/` — model weights, saved reports, and `outputs/audit/`.
- `gis_maquette/` — QGIS/GPKG maquette layer used by `src/maquette_engine.py`.

---

## Data (what is committed, what you download)

Committed, so the dashboard and audit tests run without extra downloads:

- `outputs/` (all saved artifacts and audit tables)
- `BattLeDIM-master/L-TOWN.inp` + `BattLeDIM-master/leakages_info.yalm`
- `gis_maquette/`
- `augmentation/` code and configs (not its `outputs/`)

**Not** committed (`.gitignore`): the BattLeDIM SCADA CSV files, the synthetic
`augmentation/outputs/` (≈280 MB), `raw_data_menofia/`, `review_bundle/`, and
scratch/EPANET temp files. To re-run the raw-data scripts, download the L-TOWN
dataset from the official BattLeDIM distribution (<http://battledim.ucy.ac.cy/>)
and place the `2018_*` / `2019_*` CSVs in `BattLeDIM-master/`. The audit-contract
test that needs the raw inflow CSV skips automatically when it is absent.

---

---

## Reproduce

Use Python 3.12 (the environment tested here). The default `python` on this
machine may be 3.8 and lacks the dependencies.

```powershell
py -3.12 -m pip install -r requirements.txt

# 1) Re-derive the loss estimator (fits Huber on 2018, evaluates 2019 once)
py -3.12 src/loss_estimator.py

# 2) Audit SCADA demands (units, invariance, water balance, feature test)
py -3.12 src/demand_audit.py

# 3) Rebuild the audit tables (fast; reads the artifacts above)
py -3.12 src/results_audit.py

# 4) Verify the reporting contract (19 tests, ~2 seconds)
py -3.12 -m pytest tests -q

# 5) Regenerate dashboard JSON from artifacts
py -3.12 src/prepare_dashboard_data.py

# 6) Launch the dashboard
py -3.12 -m streamlit run app.py
```

Optional (slow, retrains models):

```powershell
py -3.12 src/train_onset_detector.py
py -3.12 src/train_multiscale_localizer.py
py -3.12 src/train_v2_stgcn.py
py -3.12 src/unified_pipeline.py
py -3.12 src/baseline_dual_channel.py
```

Audit outputs:

- `outputs/audit/metrics.csv` — one row per metric (model, protocol, metric,
  value, CI, n, source, traceable, notes).
- `outputs/audit/detection_delay.csv` — per-leak detection delays.
- `outputs/audit/delay_distribution.csv` — delay summary by detector.
- `outputs/audit/detection_operating_modes.csv` — cooldown recall/precision
  Pareto front (fast mode, baseline, and intermediate settings).
- `outputs/audit/localization_metrics.csv` — model and baseline localization.
- `outputs/audit/localization_errors.csv` — per-leak errors for all methods.
- `outputs/audit/loss_estimator_2019.csv` — daily actual/predicted loss rate.
- `outputs/audit/loss_estimator_candidates.csv` — H2 selection + 2019 score per candidate.
- `outputs/audit/loss_estimator_placebo.csv` — calendar-cycle placebo (rejects seasonality).
- `outputs/audit/loss_estimator_metrics.csv` / `loss_estimator_model.json` — selected model.
- `outputs/audit/loss_metrics.csv` / `loss_sensitivity.csv` / `loss_comparison.csv` — bias, CI, ±20%, legacy comparison.
- `outputs/audit/demand_audit.csv` / `demand_audit.json` — demand unit calibration,
  year invariance, water-balance verdicts, and caveats.
- `outputs/audit/demand_balance_daily.csv` — daily full-day and night
  inflow/demand/leakage balance for 2018 and 2019.
- `outputs/audit/demand_candidates.csv` — flow vs flow+demand vs demand-only
  feature test (2018 selection, single 2019 evaluation).
- `outputs/audit/detection_threshold_sensitivity*.csv` — operating-point spread.
- `outputs/audit/results_manifest.json` — machine-readable manifest used by the
  dashboard.
- `outputs/audit/RESULTS_AUDIT.md` — human-readable audit report.

---

## Data provenance warnings

- **Menofia:** Excel timestamps span 2026-01-07 to 2026-12-07. No source letter,
  meter ID, or retrieval log is included. The dashboard labels this tab as
  **case-study data — provenance pending verification**, not "real SCADA".
- **Legacy V2 report:** `outputs/2019_v2_results.csv` reports 19/19 detection
  with median delay 2.5 h, but no current script writes it, no alarm list is
  saved, and its calibration/freeze status is unknown. It is shown as a
  reported artifact, not as the headline. The same provenance gap applies to
  `unified_2019_report.csv` and `v2_stgcn_2019_report.csv`: their generators are
  not in the repository, so those localization numbers cannot be re-derived here.
- **No pre-existing history.** The repo starts from this audited snapshot; the
  work before it was not under version control, so the single-shot claim still
  cannot be independently verified.

---

## Known engineering gaps

- `tests/` only contains audit-contract tests (they verify that reported
  numbers match saved artifacts). There is no end-to-end training test.
- `augmentation/outputs/realistic_v2/AUDIT_REPORT.json` is referenced but
  absent; regenerate it before claiming the dataset audit was run.

See [`LIMITATIONS.md`](LIMITATIONS.md) for the complete list and the defensible
claim boundary.
