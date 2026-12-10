#!/usr/bin/env python3
"""Verify, from the ACTUAL files, (a) sensor->INP mapping, (b) leak list vs leakage CSVs, and
(c) the orifice-law parameters (discharge coefficient, growth shape) implied by the real leak rates.

Writes reports to outputs/verification/ . Read-only w.r.t. the BattLeDIM dataset.
"""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ltown_aug import dataset_io, network, engine

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/pilot.yaml"))
a = ap.parse_args()
cfg = dataset_io.resolve_cfg_paths(yaml.safe_load(open(a.config)))
D = Path(cfg["paths"]["battledim_dir"])
out = Path(cfg["paths"]["output_dir"]).parent / "verification"; out.mkdir(parents=True, exist_ok=True)
rep = {}

dc = dataset_io.load_dataset_config(D)
wn = network.load_base_model(str(D / "L-TOWN.inp"))
sm = network.verify_sensors(wn, dc["pressure_sensors"], dc["flow_sensors"], dc["level_sensors"])
rep["inp"] = dict(wn.describe(level=1))
rep["yaml_network_filename"] = dc["inp_name"]
rep["sensors"] = dict(n_pressure=len(sm.pressure_nodes), flow=sm.flow_links, level=sm.level_nodes,
    flow_link_endpoints={l: [wn.get_link(l).start_node_name, wn.get_link(l).end_node_name, wn.get_link(l).link_type] for l in sm.flow_links},
    pressure_sensor_elevation={n: round(wn.get_node(n).elevation, 2) for n in sm.pressure_nodes})
# column order in SCADA files == yaml order?
for y in (2018, 2019):
    d = dataset_io.load_year(D, y)
    rep[f"{y}_pressure_cols_match_yaml"] = list(d["pressure"].columns) == sm.pressure_nodes
    rep[f"{y}_flow_cols_match_yaml"] = list(d["flow"].columns) == sm.flow_links
    rep[f"{y}_n_rows"] = {k: len(v) for k, v in d.items()}
    rep[f"{y}_nan_counts"] = {k: int(v.isna().sum().sum()) for k, v in d.items()}
    rep[f"{y}_time_regular_5min"] = bool((d["pressure"].index.to_series().diff().dropna() == pd.Timedelta("5min")).all())

# ---- leak list vs leakage csvs
L = pd.concat([dataset_io.load_year(D, 2018)["leakage"], dataset_io.load_year(D, 2019)["leakage"]]).fillna(0.0)
leaks = dc["leaks"]
rep["n_leaks_yaml"] = len(leaks); rep["n_leak_columns_csv"] = L.shape[1]
rep["yaml_pipes_eq_csv_cols"] = sorted(l["pipe"] for l in leaks) == sorted(L.columns)
rep["leak_pipes_all_valid_pipes"] = all(l["pipe"] in wn.pipe_name_list for l in leaks)
rep["leak_type_counts"] = pd.Series([l["leak_type"] for l in leaks]).value_counts().to_dict()
rows = []
for lk in leaks:
    col = L[lk["pipe"]]; nz = col[col > 0]
    rows.append(dict(pipe=lk["pipe"], type=lk["leak_type"], yaml_start=lk["start"], file_first_nonzero=nz.index[0],
                     onset_lag_h=(nz.index[0] - lk["start"]).total_seconds() / 3600, yaml_end=lk["end"], file_last_nonzero=nz.index[-1],
                     yaml_peak=lk["peak"], diameter_m=lk["diameter_m"], max_rate_m3h=col.max()))
vt = pd.DataFrame(rows); vt.to_csv(out / "leak_yaml_vs_csv.csv", index=False)
rep["abrupt_onset_exact_match"] = bool((vt[vt.type == "abrupt"].onset_lag_h.abs() < 1e-9).all())
rep["incipient_onset_lag_h_median"] = float(vt[vt.type == "incipient"].onset_lag_h.median())
rep["leak_diameter_range_m"] = [float(vt.diameter_m.min()), float(vt.diameter_m.max())]
rep["leak_max_rate_range_m3h"] = [float(vt.max_rate_m3h.min()), float(vt.max_rate_m3h.max())]

# ---- implied discharge coefficient: simulate full-area emitter (Cd=0.75 assumed only for the pressure feedback; the
# ratio below uses the simulated pressure at the leak node, so it is insensitive to that choice)
SCALE = cfg["operating_conditions"]["global_demand_scale"]["nominal"]
junctions = wn.junction_name_list
ratios, shape_rows = [], []
for lk in leaks:
    w = network.load_base_model(str(D / "L-TOWN.inp"))
    for _, j in w.junctions():
        for d in j.demand_timeseries_list: d.base_value *= SCALE
    spec = [dict(pipe_id=lk["pipe"], split_fraction=0.5)]
    nodes = network.inject_leak_nodes(w, spec)
    f = tempfile.mktemp(suffix=".inp"); network.write_inp(w, f)
    A = np.pi * lk["diameter_m"] ** 2 / 4
    c = engine.emitter_coeff_cmh(A, 0.75)
    r = engine.run_hydraulics(f, pressure_nodes=sm.pressure_nodes[:1], flow_links=sm.flow_links, level_nodes=sm.level_nodes,
        junction_names=junctions, reservoir_links=["p227", "p235"], tank_node="T1", leak_nodes=nodes,
        leak_coeff_fn=lambda t, c=c: np.array([c]), record_from_s=0)
    os.remove(f)
    h_week = r.leak_pressure[:, 0]                       # 2017 samples, one week from Monday 00:00
    idx = (np.arange(len(L)) % 2016)
    h = h_week[idx]
    base = 3600 * A * engine.SQRT_2G * np.sqrt(np.maximum(h, 1e-9))     # m3/h at Cd=1, full area
    ratio = L[lk["pipe"]].values / base                                   # = Cd * area_fraction(t)
    s = pd.Series(ratio, index=L.index)
    act = s[(L[lk["pipe"]] > 0)]
    full = act[act.index >= lk["peak"]] if lk["leak_type"] == "incipient" else act
    ratios.append(dict(pipe=lk["pipe"], type=lk["leak_type"], cd_implied_median=float(full.median()) if len(full) else np.nan,
                       cd_implied_p10=float(full.quantile(.1)) if len(full) else np.nan, cd_implied_p90=float(full.quantile(.9)) if len(full) else np.nan,
                       n_full=len(full), mean_leak_node_pressure_m=float(h[L[lk['pipe']].values > 0].mean())))
    if lk["leak_type"] == "incipient":
        g = act[(act.index >= lk["start"]) & (act.index <= lk["peak"])]
        # normalised growth (daily mean) vs normalised time
        if len(g) > 50:
            tn = ((g.index - lk["start"]) / (lk["peak"] - lk["start"])).astype(float)
            fn = g.values / float(full.median()) if len(full) else g.values
            for q in (0.1, 0.25, 0.5, 0.75, 0.9):
                m = (tn > q - 0.05) & (tn <= q + 0.05)
                if m.any(): shape_rows.append(dict(pipe=lk["pipe"], q=q, frac_of_final=float(np.median(fn[m]))))
cdf = pd.DataFrame(ratios); cdf.to_csv(out / "implied_discharge_coefficient.csv", index=False)
rep["implied_cd"] = dict(median_over_leaks=float(cdf.cd_implied_median.median()), min=float(cdf.cd_implied_median.min()), max=float(cdf.cd_implied_median.max()),
                         abrupt_median=float(cdf[cdf.type == "abrupt"].cd_implied_median.median()), incipient_median=float(cdf[cdf.type == "incipient"].cd_implied_median.median()))
if shape_rows:
    sh = pd.DataFrame(shape_rows); sh.to_csv(out / "incipient_growth_shape.csv", index=False)
    rep["incipient_growth_fraction_of_final_vs_norm_time"] = sh.groupby("q").frac_of_final.median().round(3).to_dict()
json.dump(rep, open(out / "dataset_verification.json", "w"), indent=2, default=str)
print(json.dumps(rep, indent=2, default=str))
