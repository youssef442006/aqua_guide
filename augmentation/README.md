# L-TOWN EPANET Hydraulic Data-Augmentation Pipeline — Phase 1

Generates reproducible leak scenarios on the BattLeDIM **L-TOWN** network with EPANET 2.2 (via the toolkit bundled in
WNTR), records pressure / flow / tank-level at the **original SCADA sensor locations**, and writes labelled datasets
with group-split metadata. No GNN code in this phase.

The original dataset is **read-only input**; nothing in it is modified. All output goes to `outputs/` and `logs/`.

## 1. Install

```bash
python3 -m venv .venv && source .venv/bin/activate          # Python >= 3.10 (tested 3.13)
pip install -r requirements.txt
```

Extract the archive (once; into an *empty* directory, never into this repo's `src/`):

```bash
python scripts/00_extract_archive.py /path/to/BattleIDM.rar /path/to/raw_battledim_extracted
```

Then set `paths.battledim_dir` in `configs/pilot.yaml` to the folder that contains `L-TOWN.inp`.

## 2. Run (exact commands, in order)

```bash
python scripts/01_validate_engine.py                        # engine == EpanetSimulator? demand-scale calibration vs SCADA
python scripts/02_verify_dataset.py                         # sensors, leak files, implied Cd, incipient growth shape
python -m pytest tests -q                                   # unit tests
python scripts/03_generate_scenarios.py --config configs/pilot.yaml --limit 3 --output-dir outputs/smoke   # optional smoke test
python scripts/03_generate_scenarios.py --config configs/pilot.yaml                                          # 100-scenario pilot
python scripts/04_audit_dataset.py --config configs/pilot.yaml                                               # independent audit

# Realistic dataset (fixes the 11 realism gaps: multi-week records, long incipient growth,
# noise/quantisation/dropout, detection-aligned labels, seasonal drift, wider pipe coverage)
python scripts/03_generate_scenarios.py --config configs/realistic.yaml --limit 10 --output-dir outputs/realistic_smoke
python scripts/03_generate_scenarios.py --config configs/realistic.yaml
python scripts/04_audit_dataset.py --config configs/realistic.yaml
```

`configs/pilot.yaml` stays the reproducible 7-day/100-scenario baseline. `configs/realistic.yaml`
is the dataset intended for training (30-day windows, 300 scenarios; raise `run.n_scenarios`
to 1000 for a full deep-learning run).

`--resume` skips scenarios already accepted (safe to re-run after an interruption). For a larger run,
copy `configs/realistic.yaml`, change `run_name`, `output_dir` and `n_scenarios` (keep `master_seed`
or pick a new one) — **review the smoke-test audit before launching the full run**.

## 3. Layout

```
configs/pilot.yaml          reproducible 7-day / 100-scenario baseline
configs/realistic.yaml      30-day / 300-scenario run with the full realism layer
src/ltown_aug/
  dataset_io.py             read-only loaders (';' separated, ',' decimal CSVs; yaml parser)
  network.py                sensor verification, candidate leak pipes, operating conditions, pipe splitting,
                            multi-week pattern expansion + seasonal demand envelope
  engine.py                 stepwise EPANET 2.2 run; time-varying emitters; mass-balance + leak-flow probes
  profiles.py               abrupt / gradual leak-area profiles
  scenarios.py              seeded scenario sampler (long growth, coverage, multi-leak coexistence)
  scada.py                  SCADA noise / quantisation / dropout + detection-aligned labels
  validation.py             rejection rules
  generate.py               simulate -> validate -> calibrate -> SCADA -> write; parallel; split manifest
scripts/                    00 extract, 01 engine check, 02 dataset check, 03 generate, 04 audit
tests/test_scada.py         unit tests for the SCADA / label-alignment layer
outputs/verification/       results of scripts 01/02 (real-data facts used to set parameters)
outputs/<run>/              dataset (see below)
logs/                       run logs
```

## 4. Output files (`outputs/<run>/`)

| file | content |
|---|---|
| `timeseries/<scenario_id>.parquet` | `n_rows` rows (7 days for pilot, 30 days for realistic; 5 min). `scenario_id, timestamp, step, P_<node>` (33 pressure sensors, m), `Q_PUMP_1, Q_p227, Q_p235` (m³/h), `L_T1` (tank level, m), `leak_status` (physical leak active), `n_active_leaks`, `total_leak_rate_m3h`, `leak_pipe_ids` (`p1\|p2`, empty = normal), plus the detection-aligned `leak_status_aligned` and `n_detectable_leaks` |
| `leak_labels/<scenario_id>.parquet` | long format, one row per (timestep, leak): `leak_pipe_id, leak_node_id, leak_active, leak_rate_m3h` (EPANET emitter outflow), `leak_area_fraction, leak_node_pressure_m, leak_type, leak_onset_time`, plus detection-aligned `leak_detectable`. Absent for normal scenarios |
| `masks/<scenario_id>.parquet` | only when `scada.enabled`: per-sensor availability (`True` observed, `False` dropped) for every timestep. Dropped values in `timeseries` are `NaN` |
| `sensor_dropouts.csv` | only when dropouts occur: one row per episode (`scenario_id, sensor, start_step, n_steps`) |
| `scenario_metadata.csv` | one row per scenario: category, operating regime, leak pipes, operating conditions, `reference_start`, seeds, validation metrics, runtime |
| `leak_registry.csv` | one row per leak: pipe, `in_area_c`, type, diameter, Cd, area, onset/growth/end/duration hours, plus `detection_onset_h`, `detection_lag_h`, `detectable_hours`, `detectable_fraction` |
| `scenarios.jsonl` | complete specs (re-simulate any scenario exactly) |
| `rejected_attempts.csv` | every failed attempt with reasons (rejected scenarios are re-sampled with a new attempt seed, max 3) |
| `split_manifest.csv` | `scenario_id, category, operating_regime, group_id, split` (`train`/`val`/`test`) — see §6 |
| `run_summary.json`, `AUDIT_REPORT.json` | run totals and independent audit |

Load: `pd.concat(pd.read_parquet(f) for f in sorted(Path("outputs/realistic/timeseries").glob("*.parquet")))`.
Timestamps follow each scenario's `reference_start`. In the pilot they are a fixed Monday (`2018-01-01`) encoding
time-of-week; in `realistic.yaml` a Monday is sampled across 2018 so the seasonal envelope and calendar date vary.

## 5. Modelling choices (all verified or measured from the supplied files — see `outputs/verification/`)

* **Leak model**: orifice emitter `q = Cd·A·√(2g·h)` placed at a node that splits the pipe at mid-length. The real
  BattLeDIM leak rates imply **Cd ≈ 0.744** (0.73–0.75 over all 33 leaks); we sample Cd ∈ [0.60, 0.90].
* **Diameter**: real leaks 8.8–22.9 mm; we sample 6–25 mm (log-uniform).
* **Gradual leaks**: measured on the 18 real incipient leaks: area ∝ (t/T)² (diameter grows linearly) → implemented as such.
  Pilot growth time 6–72 h; realistic growth time **48–1080 h (2–45 days, log-uniform)**, matching the real
  onset-to-peak scales (p427 ≈ 90 d, p810 ≈ 97 d) as far as a 30-day window allows. **Abrupt**: full area at onset.
* **Single / multiple leaks**: pilot 0 (25 %), 1 (45 %), 2–4 (30 %) inside a 7-day window; realistic 0 (20 %), 1 (40 %),
  2–5 (40 %) inside a 30-day window. Realistic multi-leak scenarios have a 70 % probability of being forced to
  **coexist** (clustered onsets, mostly persistent). Leak pipes stay ≥ 3–4 graph hops apart. ~12 % of leak scenarios
  include a leak inside Area C (`PRV-3` zone) so `P_n215` receives sufficient leak signatures.
* **Operating conditions** per scenario: 4 seasonal/load regimes (`winter_low` 0.82–0.94, `shoulder_nominal` 0.94–1.08, `summer_high` 1.08–1.22, `peak_stress` 1.20–1.34) with diurnal amplitude modulation (0.85–1.30), independent commercial demand mix (0.80–1.25), pipe roughness scaling (0.93–1.07), per-junction log-normal noise (σ 12 %), AR(1) pattern noise (σ 6 %), ±2 h pattern shift, independent R1/R2 reservoir heads ±2 m, and tank initial level 2.5–3.8 m. A 24 h warm-up is simulated and discarded. `realistic.yaml` also multiplies demand by `calibration.demand_scale = 0.88` (the measured best fit to real SCADA).
* **Tank level (`L_T1`) & Pump (`Q_PUMP_1`)**: `engine.py` queries `EN_PRESSURE` (code 11) for tank nodes (which in EPANET equals `Head - Elevation`, i.e. the live water level; note `EN_TANKLEVEL = 8` only returns the static initial level). `PUMP_1` switches ON below `T1 = 2.40 m` and OFF above `3.90 m` per `L-TOWN.inp` (verified across all 2018–2019 SCADA cycles), so zero-flow duration varies naturally with Area B demand.
* **Area C sensor (`P_n215`)**: `n215` is the sole pressure sensor downstream of `PRV-3` (fixed 35 m setting), so its baseline stays near `39.09 m` (`std ≈ 0.004–0.014 m`, matching real non-leak SCADA `0.009 m`) and drops strongly only when a leak occurs inside Area C.
* **Solver accuracy**: the INP has `Accuracy 0.01`. At that tolerance EPANET leaves a stale decaying emitter flow (≈1 m³/h,
  up to 9 m³/h immediately after a leak is switched off) and ≈1.5 % mass-balance error. The pipeline uses
  `accuracy 1e-5, trials 500`; off-state emitters use a 1e-6 coefficient floor (EPANET quirk with exact 0).
  Labels report exactly 0 when the leak area fraction is 0.
* **Sensors**: 33 pressure junctions, flow on `PUMP_1`, `p227`, `p235`, level of `T1` — taken from
  `dataset_configuration.yaml` and verified to exist with the right element type. **Mapped by name**: the flow CSVs list
  `p227, p235, PUMP_1` while the yaml lists `PUMP_1, p227, p235`.
* **Candidate leak pipes** exclude flow-sensor pipes, pipes touching a reservoir/tank, and (default) the **33 real leak
  pipes**, which stay untouched for evaluation on real data.

### 5.1 Realism layer (`configs/realistic.yaml`)

| gap | implementation |
|---|---|
| short 7-day windows | `run.record_hours: 720` (30 days), pattern expanded to full length |
| fast leak growth | `gradual_growth_hours: 48–1080 h`, log-uniform |
| flow 21–30 % high | `calibration.demand_scale: 0.88` applied to every scenario's demand |
| no measurement noise | AR(1) additive noise per sensor family (`scada.pressure/flow/level.noise_std`, `noise_phi`) |
| no quantisation | `scada.*.quantization: 0.01` |
| no dropouts | contiguous dropout episodes (`dropout_rate`, `dropout_min/max_steps`); values become `NaN` and `masks/` records availability |
| label misalignment | `labels.leak_rate_threshold_m3h: 0.5` + `confirm_steps: 3` (+ optional `grace_hours`) → `leak_detectable` / `leak_status_aligned` |
| too few scenarios | `run.n_scenarios: 300` (raise to 1000) |
| narrow pipe coverage | `leaks.coverage_mode: stratified`, `coverage_stride: 7` → near-uniform coverage of candidate pipes |
| weak multi-leak realism | `multi_leak_overlap_probability: 0.70`, 2–5 leaks, longer durations |
| one repeated week | `operating_conditions.seasonality` (yearly cosine + week-to-week AR(1)) and `run.reference_start_mode: random_year` |

The **physical** labels (`leak_status`, `n_active_leaks`, `total_leak_rate_m3h`) are unchanged; the aligned labels are
additive. This preserves hydraulic audit consistency while giving models a BattLeDIM-compatible target.

## 6. Avoiding train/test leakage later

* Every scenario has `scenario_id`; every leak has `leak_pipe_id` (also in `leak_registry.csv`).
* `split_manifest.csv` gives both `group_id` (connected components of the scenario–pipe graph) and a precomputed stratified group-level `split` (`train` / `val` / `test`, 70 / 15 / 15 %), guaranteeing zero overlap of `scenario_id`, `group_id`, or `leak_pipe_id` across splits. Use `dataset_io.load_split_timeseries(output_dir, "train")` so sliding windows never cross scenario boundaries.
* Real BattLeDIM leak pipes are never generated, so the real 2018/2019 data can serve as an untouched test set.
* Also split by `scenario_id` *before* any windowing; never window across scenarios.
* If you want pipe-held-out evaluation of synthetic data, choose test pipes first, then drop any group touching them
  (check the size of the connected group in `group_size_scenarios` first).

## 7. Known limitations

* The INP contains one base weekly demand shape. `realistic.yaml` adds a seasonal envelope and week-to-week drift on top,
  but it is still not a reanalysis of real 2018 weather. Even at the best global scale the clean-week flow error vs SCADA
  is ≈7 m³/h MAE (pressure MAE ≈ 0.12 m); a residual per-sensor `calibration.flow_scale` can be fitted on real clean weeks.
* Pressure sensors can *rise* slightly with a leak because the tank-fill pump control shifts timing; do not assume
  monotone pressure drops.
* SCADA noise/dropout are stochastic models fitted from the spec, not from a per-sensor study of real noise. Re-fit
  `scada.*.noise_std` / `dropout_rate` if you have per-sensor real statistics.
* Long runs are expensive: runtime scales with `n_scenarios × record_hours`. Use `--limit` and `--resume`.
* Only sensors are stored (not all 782 nodes); extending `engine.run_hydraulics` to record all nodes is straightforward if the GNN needs it.
