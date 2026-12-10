#!/usr/bin/env python3
"""(1) Check that the stepwise EPANET engine reproduces wntr.sim.EpanetSimulator on the UNMODIFIED INP.
(2) Compare the un-leaked model with the clean first SCADA week and scan the global demand scale (calibration)."""
import json, sys, tempfile, os
from pathlib import Path
import numpy as np, yaml, wntr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from ltown_aug import dataset_io, network, engine
cfg = dataset_io.resolve_cfg_paths(yaml.safe_load(open(ROOT / "configs/pilot.yaml")), ROOT); D = Path(cfg["paths"]["battledim_dir"])
out = Path(cfg["paths"]["output_dir"]).parent / "verification"; out.mkdir(parents=True, exist_ok=True)
dc = dataset_io.load_dataset_config(D)
wn = network.load_base_model(str(D / "L-TOWN.inp"))
sm = network.verify_sensors(wn, dc["pressure_sensors"], dc["flow_sensors"], dc["level_sensors"])
kw = dict(pressure_nodes=sm.pressure_nodes, flow_links=sm.flow_links, level_nodes=sm.level_nodes, junction_names=wn.junction_name_list,
          reservoir_links=["p227", "p235"], tank_node="T1", leak_nodes=[])
rep = {}
# (1) equivalence at the INP's own numerics
r_step = engine.run_hydraulics(str(D / "L-TOWN.inp"), **kw)
r_ref = wntr.sim.EpanetSimulator(wn).run_sim()
P = r_ref.node["pressure"][sm.pressure_nodes].values; F = r_ref.link["flowrate"][sm.flow_links].values * 3600
L = r_ref.node["pressure"][sm.level_nodes].values
n = min(len(P), len(r_step.pressure))
rep["engine_vs_EpanetSimulator"] = dict(
    rows_compared=n,
    max_abs_dP_m=float(np.abs(P[:n] - r_step.pressure[:n]).max()),
    max_abs_dQ_m3h=float(np.abs(F[:n] - r_step.flow[:n]).max()),
    max_abs_dL_m=float(np.abs(L[:n] - r_step.level[:n]).max()),
    level_std_m=float(r_step.level[:n].std()),
)
# (2) calibration scan with the pipeline's tight solver settings
sp = dataset_io.read_scada_csv(D / "2018_SCADA_Pressures.csv").iloc[:2017][sm.pressure_nodes].values
sf = dataset_io.read_scada_csv(D / "2018_SCADA_Flows.csv").iloc[:2017][sm.flow_links].values       # selected BY NAME (file column order differs from yaml)
rows = []
for s in (0.80, 0.84, 0.88, 0.92, 0.96, 1.00):
    w = network.load_base_model(str(D / "L-TOWN.inp"), cfg["hydraulics"])
    for _, j in w.junctions():
        for d in j.demand_timeseries_list: d.base_value *= s
    f = tempfile.mktemp(suffix=".inp"); network.write_inp(w, f)
    rr = engine.run_hydraulics(f, **{**kw, "junction_names": w.junction_name_list}); os.remove(f)
    rows.append(dict(scale=s, pressure_MAE_m=float(np.abs(rr.pressure[:2017] - sp).mean()), flow_MAE_m3h=float(np.abs(rr.flow[:2017] - sf).mean()),
                     flow_bias_m3h={k: float(v) for k, v in zip(sm.flow_links, (rr.flow[:2017] - sf).mean(0))}))
rep["calibration_scan_clean_week_2018-01-01_to_07"] = rows
rep["note"] = "Residual flow MAE at the best scale is model/demand mismatch (the INP uses one repeating weekly pattern; real demand varies by season)."
json.dump(rep, open(out / "engine_validation.json", "w"), indent=2); print(json.dumps(rep, indent=2))
