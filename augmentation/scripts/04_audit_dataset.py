#!/usr/bin/env python3
"""Independent audit of a generated dataset (reads the files on disk, does not trust in-memory results).
Usage: python scripts/04_audit_dataset.py --config configs/pilot.yaml [--n-repro 3]
Writes <output_dir>/AUDIT_REPORT.json and prints a summary."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from ltown_aug import generate, dataset_io

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(ROOT / "configs/pilot.yaml")); ap.add_argument("--n-repro", type=int, default=3)
ap.add_argument("--output-dir", default=None); a = ap.parse_args()
cfg = dataset_io.resolve_cfg_paths(yaml.safe_load(open(a.config)), ROOT)
if a.output_dir: cfg["paths"]["output_dir"] = a.output_dir
O = Path(cfg["paths"]["output_dir"]); D = Path(cfg["paths"]["battledim_dir"])
checks, rep = {}, {}
meta = pd.read_csv(O / "scenario_metadata.csv"); reg = pd.read_csv(O / "leak_registry.csv"); man = pd.read_csv(O / "split_manifest.csv")
rej = pd.read_csv(O / "rejected_attempts.csv") if (O / "rejected_attempts.csv").stat().st_size > 5 else pd.DataFrame()
ts_files = sorted((O / "timeseries").glob("*.parquet")); lab_files = sorted((O / "leak_labels").glob("*.parquet"))
mask_map = {f.stem: f for f in (O / "masks").glob("*.parquet")} if (O / "masks").exists() else {}
scada_on = bool((cfg.get("scada") or {}).get("enabled", False))
n_rows = int(cfg["run"]["record_hours"] * 3600 // cfg["run"]["report_step_s"])
rep["n_scenarios_on_disk"] = len(ts_files); rep["n_in_metadata"] = len(meta); rep["n_requested"] = cfg["run"]["n_scenarios"]
checks["every_scenario_has_timeseries_file"] = set(meta.scenario_id) == {f.stem for f in ts_files}
checks["n_accepted_equals_requested"] = len(meta) == cfg["run"]["n_scenarios"]

bad_rows, observed_nan, unmasked_drop, inf_cells, bad_ts = [], 0, 0, 0, []
label_mismatch, onset_mismatch, aligned_mismatch, non_quantized = [], [], [], []
missing_fractions = []
allts = []
q = float((cfg.get("scada") or {}).get("quantization", 0.0) or 0.0)
for f in ts_files:
    df = pd.read_parquet(f); allts.append(df)
    sid = f.stem
    if len(df) != n_rows: bad_rows.append(sid)
    scols = [c for c in df.columns if c[:2] in ("P_", "Q_", "L_")]
    vals_all = df[scols].to_numpy(dtype=float) if scols else np.zeros((len(df), 0))
    inf_cells += int(np.isinf(vals_all).sum())

    mf = mask_map.get(sid)
    if mf is not None:
        mask = pd.read_parquet(mf)
        obs = mask[scols].to_numpy(dtype=bool) if (scols and set(scols).issubset(mask.columns)) else np.ones_like(vals_all, dtype=bool)
        observed_nan += int(np.isnan(vals_all[obs]).sum())
        if (~obs).any():
            unmasked_drop += int((~np.isnan(vals_all[~obs])).sum())
        missing_fractions.append(float((~obs).mean()))
        finite = vals_all[obs & np.isfinite(vals_all)]
        # float32 storage adds relative error when dividing by the 0.01 grid; allow 1e-2
        # of a grid step before calling a value non-quantised.
        if q > 0 and finite.size and float(np.mean(np.abs(finite / q - np.round(finite / q)) > 1e-2)) > 0.01:
            non_quantized.append(sid)
    else:
        observed_nan += int(np.isnan(vals_all).sum())

    if not (df.timestamp.diff().dropna() == pd.Timedelta(seconds=cfg["run"]["report_step_s"])).all(): bad_ts.append(sid)
    spec_pipes = set(filter(None, df.leak_pipe_ids.iloc[0].split("|")))
    lf = O / "leak_labels" / f"{sid}.parquet"
    if spec_pipes:
        lab = pd.read_parquet(lf)
        if set(lab.leak_pipe_id) != spec_pipes: label_mismatch.append(sid)
        tot = lab.groupby("step").leak_rate_m3h.sum().reindex(df.step).values
        if not np.allclose(tot, df.total_leak_rate_m3h.values, atol=1e-3): label_mismatch.append(sid + ":total")
        act = lab.groupby("step").leak_active.sum().reindex(df.step).values
        if not (act == df.n_active_leaks.values).all(): label_mismatch.append(sid + ":n_active")
        for pid, g in lab.groupby("leak_pipe_id"):
            first_active = g.timestamp[g.leak_active].min()
            if first_active != g.leak_onset_time.iloc[0]: onset_mismatch.append(f"{sid}:{pid}")
            if (g.leak_rate_m3h[~g.leak_active & (g.timestamp < g.leak_onset_time)] != 0).any(): label_mismatch.append(f"{sid}:{pid}:rate_before_onset")
        if "leak_detectable" in lab.columns and "leak_status_aligned" in df.columns:
            exp = lab.groupby("step").leak_detectable.sum().reindex(df.step).fillna(0).astype(int).values
            if not (exp == df.n_detectable_leaks.values).all(): aligned_mismatch.append(sid + ":count")
            if not ((exp > 0) == df.leak_status_aligned.values).all(): aligned_mismatch.append(sid + ":status")
            if (lab.leak_detectable & ~lab.leak_active).any(): aligned_mismatch.append(sid + ":before_onset")
    else:
        if (df.total_leak_rate_m3h != 0).any() or df.leak_status.any(): label_mismatch.append(sid + ":normal_has_leak")
        if lf.exists(): label_mismatch.append(sid + ":normal_has_label_file")
        if "leak_status_aligned" in df.columns and df.leak_status_aligned.any(): label_mismatch.append(sid + ":normal_aligned")
checks["all_files_have_expected_rows"] = not bad_rows; rep["files_with_wrong_row_count"] = bad_rows
checks["no_nan_or_inf_in_observed_values"] = (observed_nan == 0 and inf_cells == 0)
rep["observed_nan_or_inf_cells"] = observed_nan + inf_cells
checks["timestamps_regular_5min"] = not bad_ts
checks["leak_labels_consistent_with_timeseries"] = not label_mismatch; rep["label_mismatches"] = label_mismatch[:10]
checks["leak_onset_label_matches_first_active_row"] = not onset_mismatch; rep["onset_mismatches"] = onset_mismatch[:10]
if "leak_status_aligned" in allts[0].columns:
    checks["detection_aligned_labels_consistent"] = not aligned_mismatch; rep["aligned_label_mismatches"] = aligned_mismatch[:10]
if scada_on:
    checks["dropped_samples_are_masked_nan"] = unmasked_drop == 0; rep["unmasked_dropped_cells"] = unmasked_drop
    checks["sensor_values_quantized"] = not non_quantized; rep["scenarios_not_quantized"] = non_quantized[:10]
    checks["mask_files_present"] = len(mask_map) == len(ts_files); rep["n_mask_files"] = len(mask_map)
    if missing_fractions:
        rep["sensor_missing_fraction"] = {
            "scenario_min": float(np.min(missing_fractions)),
            "scenario_median": float(np.median(missing_fractions)),
            "scenario_max": float(np.max(missing_fractions)),
        }
else:
    rep["scada_postprocessing"] = "disabled"

# ---- composition
rep["category_counts"] = meta.category.value_counts().to_dict()
if "operating_regime" in meta.columns:
    rep["operating_regime_counts"] = meta.operating_regime.value_counts().to_dict()
    rep["global_demand_scale_range"] = [float(meta.global_demand_scale.min()), float(meta.global_demand_scale.max())]
rep["n_leaks_per_scenario"] = meta.n_leaks.value_counts().sort_index().to_dict()
rep["leak_type_counts"] = reg.leak_type.value_counts().to_dict()
rep["distinct_leak_pipes"] = int(reg.leak_pipe_id.nunique()); rep["total_leaks"] = len(reg)
rep["leaks_with_repair"] = int(reg.end_h.notna().sum())
if "in_area_c" in reg.columns:
    rep["area_c_leak_count"] = int(reg.in_area_c.sum())
if "duration_h" in reg.columns and reg.duration_h.notna().any():
    rep["repaired_leak_duration_h_range"] = [float(reg.duration_h.min()), float(reg.duration_h.max())]
for c in ("diameter_m", "discharge_coeff", "onset_h", "growth_h"):
    rep[f"{c}_range"] = [float(reg[c].min()), float(reg[c].max())]
if "is_persistent" in reg.columns:
    rep["persistent_leak_fraction"] = float(reg.is_persistent.mean())
if "detection_lag_h" in reg.columns and reg.detection_lag_h.notna().any():
    rep["detection_lag_h"] = {
        "min": float(reg.detection_lag_h.min()),
        "median": float(reg.detection_lag_h.median()),
        "max": float(reg.detection_lag_h.max()),
    }
if "reference_start" in meta.columns:
    rep["distinct_reference_starts"] = int(meta.reference_start.nunique())

all_df = pd.concat(allts, ignore_index=True)
if "n_active_leaks" in all_df.columns:
    rep["max_simultaneous_active_leaks"] = int(all_df.n_active_leaks.max())
rep["leak_status_true_fraction"] = float(all_df["leak_status"].mean())
pc = [c for c in all_df.columns if c.startswith("P_")]; qc = [c for c in all_df.columns if c.startswith("Q_")]
lc = [c for c in all_df.columns if c.startswith("L_")]
rep["pressure_range_m"] = [float(all_df[pc].min().min()), float(all_df[pc].max().max())]
rep["flow_range_m3h"] = {c: [float(all_df[c].min()), float(all_df[c].max())] for c in qc}

# ---- Tank level, Pump duty cycle, and P_n215 diagnostics
if lc:
    l_std = all_df.groupby("scenario_id")[lc[0]].std()
    rep["tank_level_range_m"] = [float(all_df[lc[0]].min()), float(all_df[lc[0]].max())]
    rep["tank_level_within_scenario_std"] = {
        "min": float(l_std.min()), "median": float(l_std.median()), "max": float(l_std.max())
    }
    checks["tank_level_varies_over_time"] = bool((l_std > 0.05).all())
if "Q_PUMP_1" in all_df.columns:
    pump_zero = all_df.groupby("scenario_id")["Q_PUMP_1"].apply(lambda s: float((s == 0).mean()))
    rep["pump_zero_fraction"] = {
        "overall": float((all_df["Q_PUMP_1"] == 0).mean()),
        "scenario_min": float(pump_zero.min()),
        "scenario_median": float(pump_zero.median()),
        "scenario_max": float(pump_zero.max()),
    }
if "P_n215" in all_df.columns:
    n215_std = all_df.groupby("scenario_id")["P_n215"].std()
    area_c_sids = set(reg.loc[reg.get("in_area_c", pd.Series(False, index=reg.index)) == True, "scenario_id"]) if "in_area_c" in reg.columns else set()
    rep["p_n215_summary"] = {
        "overall_min": float(all_df["P_n215"].min()),
        "overall_max": float(all_df["P_n215"].max()),
        "non_area_c_std_median": float(n215_std[~n215_std.index.isin(area_c_sids)].median()) if len(n215_std) else 0.0,
        "area_c_leak_std_max": float(n215_std[n215_std.index.isin(area_c_sids)].max()) if area_c_sids else None,
    }

rep["leak_rate_m3h_peak_per_leak"] = dict(zip(["min", "median", "max"], [float(x) for x in np.percentile(
    pd.concat([pd.read_parquet(f) for f in lab_files]).groupby(["scenario_id", "leak_pipe_id"]).leak_rate_m3h.max(), [0, 50, 100])]))
for c in ("max_sensor_pressure_drop_m", "max_sensor_pressure_rise_m", "mass_balance_max_rel", "leak_flow_rel_err", "min_junction_pressure_m"):
    if c in meta: rep[c] = meta[c].describe()[["min", "50%", "max"]].round(5).to_dict()
lk = meta[meta.n_leaks > 0]
if "max_sensor_pressure_drop_m" in meta.columns:
    rep["leak_scenarios_with_sensor_pressure_drop_lt_0.2m"] = int((lk.max_sensor_pressure_drop_m < 0.2).sum())
    rep["leak_scenarios_with_sensor_pressure_drop_lt_0.5m"] = int((lk.max_sensor_pressure_drop_m < 0.5).sum())
rep["runtime_s_per_scenario"] = meta.runtime_s.describe()[["mean", "max"]].round(2).to_dict()
# ---- rejections
rep["n_rejected_attempts"] = int(len(rej))
if len(rej):
    rep["rejection_reasons"] = rej.reasons.str.extract(r"^([a-z_]+)")[0].value_counts().to_dict()
# ---- sanity vs real SCADA (clean first week): synthetic NORMAL scenarios compared sensor by sensor
dc = dataset_io.load_dataset_config(D)
sp = dataset_io.read_scada_csv(D / "2018_SCADA_Pressures.csv").iloc[:2016]; sf = dataset_io.read_scada_csv(D / "2018_SCADA_Flows.csv").iloc[:2016]
normal_ids = set(meta[meta.category == "normal"].scenario_id)
nd = all_df[all_df.scenario_id.isin(normal_ids)]
if len(nd):
    # Real week 1 is January (winter).  If scenarios carry a calendar start, compare
    # winter-start normals only; otherwise compare all normals (pilot behaviour).
    nd_cmp = nd
    if "reference_doy" in meta.columns and meta.reference_doy.notna().any():
        winter_ids = set(meta.loc[(meta.reference_doy <= 45) | (meta.reference_doy >= 340), "scenario_id"])
        winter = nd[nd.scenario_id.isin(winter_ids)]
        if len(winter):
            nd_cmp = winter
            rep["normal_vs_real_comparison"] = "winter_start_scenarios"
    mean_syn = nd_cmp.groupby("scenario_id")[pc].mean().mean(); mean_real = sp.mean()
    rep["normal_vs_real_week1_pressure_mean_abs_diff_m"] = float(np.nanmean(np.abs(mean_syn.values - mean_real[[c[2:] for c in pc]].values)))
    rep["normal_vs_real_week1_flow_mean_m3h"] = {c[2:]: dict(synthetic=float(nd_cmp[c].mean()), real=float(sf[c[2:]].mean())) for c in qc}
# ---- group split safety
leaky = man[man.n_leaks > 0].groupby("group_id").leak_pipe_ids.apply(lambda s: set("|".join(s).split("|")))
seen = {}; viol = 0
for g, pipes in leaky.items():
    for p in pipes:
        if p in seen and seen[p] != g: viol += 1
        seen[p] = g
checks["each_leak_pipe_belongs_to_exactly_one_split_group"] = viol == 0
if "split" in man.columns:
    rep["split_counts"] = man["split"].value_counts().to_dict()
    split_pipe_sets = {}
    for sp_name, grp in man[man.n_leaks > 0].groupby("split"):
        split_pipe_sets[sp_name] = set("|".join(grp.leak_pipe_ids).split("|"))
    sp_keys = list(split_pipe_sets.keys())
    pipe_overlap = any(split_pipe_sets[sp_keys[i]] & split_pipe_sets[sp_keys[j]]
                       for i in range(len(sp_keys)) for j in range(i + 1, len(sp_keys)))
    group_overlap = man.groupby("group_id")["split"].nunique().max() > 1
    checks["no_group_or_pipe_leakage_across_splits"] = (not pipe_overlap) and (not group_overlap)
rep["n_split_groups"] = int(man.group_id.nunique()); rep["largest_group_n_scenarios"] = int(man.group_size_scenarios.max())
real_pipes = {l["pipe"] for l in dc["leaks"]}
checks["no_real_BattLeDIM_leak_pipe_used"] = (not cfg["exclusions"]["reserve_real_leak_pipes"]) or not (set(reg.leak_pipe_id) & real_pipes)
checks["flow_sensor_pipes_never_leaking"] = not (set(reg.leak_pipe_id) & set(dc["flow_sensors"]))
# ---- reproducibility: re-simulate stored specs and compare with the stored parquet
rng = np.random.default_rng(0); specs = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(O / "scenarios.jsonl")}
ids = list(rng.choice(sorted(specs), size=min(a.n_repro, len(specs)), replace=False)); repro = {}
for sid in ids:
    out = generate.simulate_scenario(specs[sid], cfg)
    old = pd.read_parquet(O / "timeseries" / f"{sid}.parquet")
    if not out["accepted"]: repro[sid] = "re-simulation rejected"; continue
    new, _, mask_new, _, _ = out["tables"]
    cols = [c for c in old.columns if c[:2] in ("P_", "Q_", "L_")]
    old_v = old[cols].to_numpy(dtype=float); new_v = new[cols].to_numpy(dtype=float)
    if old_v.shape != new_v.shape:
        repro[sid] = "shape mismatch"; continue
    if not np.array_equal(np.isnan(old_v), np.isnan(new_v)):
        repro[sid] = "nan-pattern mismatch"; continue
    diff = np.abs(np.nan_to_num(old_v, nan=0.0) - np.nan_to_num(new_v, nan=0.0))
    repro[sid] = float(diff.max()) if diff.size else 0.0
    mf = mask_map.get(sid)
    if mf is not None and mask_new is not None:
        m_old = pd.read_parquet(mf)
        mc = [c for c in cols if c in m_old.columns]
        if mc and not np.array_equal(m_old[mc].to_numpy(dtype=bool), mask_new[mc].to_numpy(dtype=bool)):
            repro[sid] = "mask mismatch"
rep["reproducibility_max_abs_diff"] = repro
checks["re_simulation_reproduces_stored_data"] = all(isinstance(v, float) and v < 1e-4 for v in repro.values())
rep["checks"] = checks; rep["ALL_CHECKS_PASSED"] = all(checks.values())
json.dump(rep, open(O / "AUDIT_REPORT.json", "w"), indent=2, default=float)
print(json.dumps(rep, indent=2, default=float))
