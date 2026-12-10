"""Scenario simulation + dataset writing + parallel orchestration."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset_io, engine, network, profiles, scenarios, scada, validation

log = logging.getLogger("ltown_aug")

_CTX: dict = {}   # per-process cache (base model, sensors, candidates, ...)


def _context(cfg: dict) -> dict:
    """Build (once per process) everything that does not depend on the scenario."""
    cfg = dataset_io.resolve_cfg_paths(cfg)
    key = cfg["paths"]["battledim_dir"]
    if _CTX.get("key") == key:
        return _CTX
    D = Path(cfg["paths"]["battledim_dir"])
    inp = str(D / "L-TOWN.inp")
    wn = network.load_base_model(inp)
    dc = dataset_io.load_dataset_config(D)
    sm = network.verify_sensors(wn, dc["pressure_sensors"], dc["flow_sensors"], dc["level_sensors"])
    excl = set(cfg["exclusions"].get("extra_excluded_pipes", []))
    real_leak_pipes = sorted({l["pipe"] for l in dc["leaks"]})
    if cfg["exclusions"]["reserve_real_leak_pipes"]:
        excl |= set(real_leak_pipes)
    cands = network.candidate_leak_pipes(wn, sm, excl, cfg["exclusions"]["min_pipe_length_m"])
    area_c_cands = network.area_c_candidate_pipes(wn, cands, anchor_node="n215")
    g = network.pipe_graph(wn)
    link_ends = {n: (l.start_node_name, l.end_node_name) for n, l in wn.links()}
    res_links = [n for n, l in wn.pipes() if l.start_node_name in wn.reservoir_name_list or l.end_node_name in wn.reservoir_name_list]
    _CTX.update(key=key, inp=inp, wn=wn, sm=sm, cands=cands, area_c_cands=area_c_cands, graph=g, link_ends=link_ends,
                real_leak_pipes=real_leak_pipes, reservoir_links=res_links,
                tank=wn.tank_name_list[0] if wn.tank_name_list else None)
    return _CTX


def _run_one(spec: dict, cfg: dict, ctx: dict, with_leaks: bool):
    """Build the scenario INP and simulate it. Returns (HydraulicResult, leak_coeff_fn, nodes)."""
    run = cfg["run"]
    warm_s = int(run["warmup_hours"] * 3600)
    rec_s = int(run["record_hours"] * 3600)
    step_s = int(run["report_step_s"])
    # +2 covers the final (dropped) end point and any rounding in EPANET's step indexing.
    n_pattern_steps = int((warm_s + rec_s) / step_s) + 2
    wn = network.load_base_model(ctx["inp"], cfg.get("hydraulics"))
    network.apply_operating_conditions(wn, spec["operating_conditions"], n_steps=n_pattern_steps, dt_s=step_s)
    wn.options.time.duration = warm_s + rec_s
    leaks = [dict(l) for l in spec["leaks"]] if with_leaks else []
    nodes = network.inject_leak_nodes(wn, leaks) if leaks else []
    fd, path = tempfile.mkstemp(suffix=".inp", prefix=f"{spec['scenario_id']}_")
    os.close(fd)
    try:
        network.write_inp(wn, path)

        def coeff_fn(t_s):
            tr = t_s - warm_s
            out = np.zeros(len(leaks))
            for i, lk in enumerate(leaks):
                f = float(profiles.area_fraction(tr, onset_s=lk["onset_s"], leak_type=lk["leak_type"], growth_s=lk["growth_s"], end_s=lk["end_s"]))
                out[i] = engine.emitter_coeff_cmh(lk["area_m2"] * f, lk["discharge_coeff"])
            return out

        res = engine.run_hydraulics(
            path, pressure_nodes=ctx["sm"].pressure_nodes, flow_links=ctx["sm"].flow_links, level_nodes=ctx["sm"].level_nodes,
            junction_names=wn.junction_name_list, reservoir_links=ctx["reservoir_links"], tank_node=ctx["tank"],
            leak_nodes=nodes, leak_coeff_fn=coeff_fn, report_step_s=run["report_step_s"], record_from_s=warm_s,
            check_every_steps=cfg["validation"]["check_every_steps"])
        return res, coeff_fn, nodes, leaks
    finally:
        os.remove(path)


def simulate_scenario(spec: dict, cfg: dict) -> dict:
    """Simulate one scenario spec (+ paired no-leak baseline), validate, and return an outcome dict."""
    ctx = _context(cfg)
    run = cfg["run"]
    warm_s = int(run["warmup_hours"] * 3600)
    n_rows = int(run["record_hours"] * 3600 // run["report_step_s"])
    out = dict(spec=spec, accepted=False, reasons=[], metrics={}, tables=None)
    t0 = time.time()
    try:
        res, coeff_fn, nodes, leaks = _run_one(spec, cfg, ctx, with_leaks=True)
    except engine.HydraulicError as e:
        out["reasons"] = [f"epanet_error: {e}"]
        out["metrics"]["runtime_s"] = time.time() - t0
        return out
    reasons, m = validation.validate(
        res, spec, cfg, leak_coeffs_fn=coeff_fn, warmup_s=warm_s, n_rows_expected=n_rows,
        flow_names=ctx["sm"].flow_links, supply_links=ctx["reservoir_links"])
    base = None
    if cfg["validation"]["paired_baseline"]:
        try:
            base, _, _, _ = _run_one(spec, cfg, ctx, with_leaks=False)
            b_reasons, bm = validation.validate(base, dict(spec, leaks=[]), cfg, leak_coeffs_fn=lambda t: np.zeros(0), warmup_s=warm_s,
                                               n_rows_expected=n_rows, flow_names=ctx["sm"].flow_links, supply_links=ctx["reservoir_links"])
            if b_reasons:
                reasons.append("paired_baseline_invalid:" + ",".join(b_reasons))
        except engine.HydraulicError as e:
            reasons.append(f"paired_baseline_epanet_error: {e}")
    if reasons:
        out["reasons"], out["metrics"] = reasons, m
        out["metrics"]["runtime_s"] = time.time() - t0
        return out

    # ---------------- build output tables ----------------
    ref_start = spec.get("reference_start") or run["reference_start"]
    ts = pd.Timestamp(ref_start) + pd.to_timedelta(np.arange(n_rows) * run["report_step_s"], unit="s")
    t_rel = res.times_s[:n_rows].astype(float) - warm_s            # seconds since start of the recorded window
    df = pd.DataFrame({"scenario_id": spec["scenario_id"], "timestamp": ts, "step": np.arange(n_rows, dtype=np.int32)})
    for i, n in enumerate(ctx["sm"].pressure_nodes):
        df[f"P_{n}"] = res.pressure[:n_rows, i].astype(np.float32)
    for i, n in enumerate(ctx["sm"].flow_links):
        df[f"Q_{n}"] = res.flow[:n_rows, i].astype(np.float32)
    for i, n in enumerate(ctx["sm"].level_nodes):
        df[f"L_{n}"] = res.level[:n_rows, i].astype(np.float32)
    n_active = np.zeros(n_rows, dtype=np.int16)
    lab_rows = []
    for i, lk in enumerate(leaks):
        act = profiles.active_mask(t_rel, onset_s=lk["onset_s"], end_s=lk["end_s"])
        frac = profiles.area_fraction(t_rel, onset_s=lk["onset_s"], leak_type=lk["leak_type"], growth_s=lk["growth_s"], end_s=lk["end_s"])
        n_active += act.astype(np.int16)
        lab_rows.append(pd.DataFrame(dict(
            scenario_id=spec["scenario_id"], timestamp=ts, step=np.arange(n_rows, dtype=np.int32), leak_pipe_id=lk["pipe_id"],
            leak_node_id=lk["node_id"], leak_active=act,
            # exact 0 while the area fraction is 0 (removes the ~1e-5 m3/h numerical floor of the 'off' emitter)
            leak_rate_m3h=np.where(frac > 0, res.leak_flow[:n_rows, i], 0.0).astype(np.float32),
            leak_area_fraction=frac.astype(np.float32), leak_node_pressure_m=res.leak_pressure[:n_rows, i].astype(np.float32),
            leak_type=lk["leak_type"], leak_onset_time=ts[0] + pd.Timedelta(seconds=lk["onset_s"]))))
    labels = pd.concat(lab_rows, ignore_index=True) if lab_rows else None
    df["leak_status"] = n_active > 0
    df["n_active_leaks"] = n_active
    df["total_leak_rate_m3h"] = (labels.groupby("step").leak_rate_m3h.sum().reindex(range(n_rows)).values if lab_rows else np.zeros(n_rows)).astype(np.float32)
    df["leak_pipe_ids"] = "|".join(l["pipe_id"] for l in leaks)

    # sensitivity metrics versus the paired no-leak run (flags only; they never reject)
    if base is not None:
        dP = res.pressure[:n_rows] - base.pressure[:n_rows]
        m["max_sensor_pressure_drop_m"] = float(-dP.min())
        m["max_sensor_pressure_rise_m"] = float(dP.max())
        sup_idx = [ctx["sm"].flow_links.index(n) for n in ctx["reservoir_links"] if n in ctx["sm"].flow_links]
        dQ = res.flow[:n_rows] - base.flow[:n_rows]
        m["max_flow_sensor_change_m3h"] = float(np.abs(dQ).max())
        m["mean_extra_supply_m3h_after_onset"] = float(dQ[:, sup_idx].sum(1)[df["leak_status"].values].mean()) if (sup_idx and df["leak_status"].any()) else 0.0

    # ---------------- domain calibration on the recorded sensors ----------------
    cal = cfg.get("calibration") or {}
    fscale = float(cal.get("flow_scale", 1.0) or 1.0)
    foff = float(cal.get("flow_offset_m3h", 0.0) or 0.0)
    poff = float(cal.get("pressure_offset_m", 0.0) or 0.0)
    qcols = [c for c in df.columns if c.startswith("Q_")]
    pcols = [c for c in df.columns if c.startswith("P_")]
    if qcols and (fscale != 1.0 or foff != 0.0):
        df[qcols] = (df[qcols].astype(float) * fscale + foff).astype(np.float32)
    if pcols and poff != 0.0:
        df[pcols] = (df[pcols].astype(float) + poff).astype(np.float32)

    # ---------------- SCADA realism: noise, quantisation, sensor dropouts ----------------
    scada_cfg = cfg.get("scada") or {}
    scada_seed = int(spec["operating_conditions"].get("noise_seed", spec.get("master_seed", 0)))
    scada_seed += int(scada_cfg.get("seed_offset", 0) or 0)
    df, mask, dropouts = scada.apply_scada(df, scada_cfg, scada_seed)

    # ---------------- detection-aligned labels (threshold + confirmation + grace) ----------------
    labels, det_info = scada.apply_detection_labels(
        labels, cfg.get("labels") or {}, df, time_step_s=run["report_step_s"])

    m["scada_enabled"] = bool(scada_cfg.get("enabled", False))
    m["n_sensor_dropout_events"] = int(len(dropouts))
    m["n_rows"] = int(n_rows)
    m["n_pattern_steps"] = int((warm_s + n_rows * run["report_step_s"]) / run["report_step_s"]) + 2
    m["n_hydraulic_steps"] = res.n_hyd_steps
    m["runtime_s"] = time.time() - t0
    out.update(accepted=True, metrics=m, tables=(df, labels, mask, dropouts, det_info))
    return out


def _worker(args):
    spec, cfg = args
    try:
        return simulate_scenario(spec, cfg)
    except Exception as e:  # never let one scenario kill the pool
        return dict(spec=spec, accepted=False, reasons=[f"unexpected_exception: {e!r}", traceback.format_exc()], metrics={}, tables=None)


def _spec_row(spec: dict) -> dict:
    oc = spec["operating_conditions"]
    return dict(
        scenario_id=spec["scenario_id"], attempt=spec["attempt"], category=spec["category"], n_leaks=spec["n_leaks"],
        leak_pipe_ids="|".join(l["pipe_id"] for l in spec["leaks"]), master_seed=spec["master_seed"],
        operating_regime=oc.get("regime", "default"),
        global_demand_scale=oc["global_demand_scale"],
        commercial_demand_scale=oc.get("commercial_demand_scale", 1.0),
        pattern_amplitude_scale=oc.get("pattern_amplitude_scale", 1.0),
        roughness_scale=oc.get("roughness_scale", 1.0),
        pattern_shift_steps=oc["pattern_shift_steps"], noise_seed=oc["noise_seed"],
        reference_start=spec.get("reference_start", ""),
        reference_doy=oc.get("reference_doy"),
        tank_init_level_m=list(oc["tank_init_level_m"].values())[0],
        **{f"reservoir_head_offset_{k}_m": v for k, v in oc["reservoir_head_offset_m"].items()},
    )


def _leak_rows(spec: dict, area_c_set: set[str] | None = None,
               label_info: dict | None = None) -> list[dict]:
    rows = []
    label_info = label_info or {}
    for l in spec["leaks"]:
        end_h = l["end_s"] / 3600.0 if l["end_s"] is not None else None
        dur_h = (end_h - l["onset_s"] / 3600.0) if end_h is not None else None
        det = label_info.get(l["pipe_id"], {}) or {}
        rows.append(dict(
            scenario_id=spec["scenario_id"], leak_pipe_id=l["pipe_id"],
            leak_node_id=f"{network.LEAK_NODE_PREFIX}{l['pipe_id']}",
            in_area_c=(l["pipe_id"] in area_c_set) if area_c_set is not None else False,
            leak_type=l["leak_type"], diameter_m=l["diameter_m"], discharge_coeff=l["discharge_coeff"],
            area_m2=l["area_m2"], split_fraction=l["split_fraction"],
            onset_s=l["onset_s"], onset_h=l["onset_s"] / 3600.0, growth_h=l["growth_s"] / 3600.0,
            end_h=end_h, duration_h=dur_h, is_persistent=(end_h is None),
            detection_onset_h=det.get("detection_onset_h"),
            detection_lag_h=det.get("detection_lag_h"),
            detectable_hours=det.get("detectable_hours"),
            detectable_fraction=det.get("detectable_fraction"),
        ))
    return rows


def run_generation(cfg: dict, resume: bool = False, limit: int | None = None, max_attempts: int = 3) -> dict:
    cfg = dataset_io.resolve_cfg_paths(cfg)
    out_dir = Path(cfg["paths"]["output_dir"])
    (out_dir / "timeseries").mkdir(parents=True, exist_ok=True)
    (out_dir / "leak_labels").mkdir(exist_ok=True)
    (out_dir / "masks").mkdir(exist_ok=True)
    (out_dir / "status").mkdir(exist_ok=True)
    ctx = _context(cfg)
    N = cfg["run"]["n_scenarios"] if limit is None else min(limit, cfg["run"]["n_scenarios"])
    workers = int(cfg["run"]["n_workers"])
    log.info("Generating %d scenarios (%d candidate leak pipes, %d Area-C pipes, %d reserved real-leak pipes excluded) with %d workers",
             N, len(ctx["cands"]), len(ctx["area_c_cands"]), len(ctx["real_leak_pipes"]) if cfg["exclusions"]["reserve_real_leak_pipes"] else 0, workers)

    def make_spec(i, attempt):
        return scenarios.sample_scenario(i, attempt, cfg, ctx["cands"], ctx["graph"], ctx["link_ends"],
                                         ctx["wn"].tank_name_list, ctx["wn"].reservoir_name_list,
                                         area_c_candidates=ctx["area_c_cands"])

    pending = {}
    done_ok = {}
    rejected_log = []
    dropout_log = []
    det_info_all = {}
    for i in range(N):
        sid = f"S{i:06d}"
        st = out_dir / "status" / f"{sid}.json"
        if resume and st.exists() and json.loads(st.read_text()).get("accepted"):
            prev = json.loads(st.read_text())
            done_ok[i] = prev
            for d in (prev.get("dropouts") or []):
                dropout_log.append(dict(scenario_id=sid, **d))
            det_info_all[sid] = prev.get("det_info") or {}
            continue
        pending[i] = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for i, att in pending.items():
            futs[ex.submit(_worker, (make_spec(i, att), cfg))] = (i, att)
        while futs:
            for fut in as_completed(list(futs)):
                i, att = futs.pop(fut)
                r = fut.result()
                sid = r["spec"]["scenario_id"]
                if r["accepted"]:
                    df, labels, mask, dropouts, det_info = r["tables"]
                    df.to_parquet(out_dir / "timeseries" / f"{sid}.parquet", index=False)
                    if labels is not None:
                        labels.to_parquet(out_dir / "leak_labels" / f"{sid}.parquet", index=False)
                    if mask is not None:
                        mask.to_parquet(out_dir / "masks" / f"{sid}.parquet", index=False)
                    for d in (dropouts or []):
                        dropout_log.append(dict(scenario_id=sid, **d))
                    det_info_all[sid] = det_info or {}
                    rec = dict(accepted=True, attempt=att, spec=r["spec"], metrics=r["metrics"],
                               dropouts=dropouts or [], det_info=det_info or {})
                    (out_dir / "status" / f"{sid}.json").write_text(json.dumps(rec, default=float))
                    done_ok[i] = rec
                    log.info("%s OK  attempt=%d cat=%s leaks=%s %.1fs", sid, att, r["spec"]["category"], r["spec"]["n_leaks"], r["metrics"]["runtime_s"])
                else:
                    rejected_log.append(dict(scenario_id=sid, attempt=att, category=r["spec"]["category"], leak_pipe_ids="|".join(l["pipe_id"] for l in r["spec"]["leaks"]),
                                             reasons=" ; ".join(r["reasons"])[:500], **{k: v for k, v in r["metrics"].items() if isinstance(v, (int, float))}))
                    log.warning("%s REJECTED attempt=%d: %s", sid, att, r["reasons"][:3])
                    if att + 1 < max_attempts:
                        nf = ex.submit(_worker, (make_spec(i, att + 1), cfg))
                        futs[nf] = (i, att + 1)
                break
    # ------------- metadata -------------
    ids = sorted(done_ok)
    specs = [done_ok[i]["spec"] for i in ids]
    meta = pd.DataFrame([{**_spec_row(s), **{k: v for k, v in done_ok[i]["metrics"].items()}} for i, s in zip(ids, specs)])
    meta.to_csv(out_dir / "scenario_metadata.csv", index=False)
    reg = pd.DataFrame([r for s in specs
                        for r in _leak_rows(s, area_c_set=set(ctx["area_c_cands"]),
                                            label_info=det_info_all.get(s["scenario_id"]))])
    reg.to_csv(out_dir / "leak_registry.csv", index=False)
    if dropout_log:
        pd.DataFrame(dropout_log).to_csv(out_dir / "sensor_dropouts.csv", index=False)
    with open(out_dir / "scenarios.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps(s, default=float) + "\n")
    rej = pd.DataFrame(rejected_log)
    rej.to_csv(out_dir / "rejected_attempts.csv", index=False)
    build_split_manifest(meta, reg, ctx, cfg).to_csv(out_dir / "split_manifest.csv", index=False)
    summary = dict(n_requested=N, n_accepted=len(ids), n_rejected_attempts=len(rej), wall_time_s=time.time() - t_start,
                   reserved_real_leak_pipes=ctx["real_leak_pipes"] if cfg["exclusions"]["reserve_real_leak_pipes"] else [],
                   scada_enabled=bool((cfg.get("scada") or {}).get("enabled", False)),
                   calibration=dict(cfg.get("calibration") or {}),
                   record_hours=cfg["run"]["record_hours"],
                   n_sensor_dropout_events=int(len(dropout_log)),
                   distinct_leak_pipes=int(reg.leak_pipe_id.nunique()) if len(reg) else 0)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_split_manifest(meta: pd.DataFrame, reg: pd.DataFrame, ctx: dict, cfg: dict) -> pd.DataFrame:
    """One row per scenario with ``group_id`` and a leak-safe ``split`` ('train'/'val'/'test').

    Scenarios sharing ANY leak pipe get the same ``group_id`` (connected components of the scenario-pipe graph).
    Groups are then assigned atomically to ``train`` / ``val`` / ``test`` (never splitting a group or scenario
    across splits) while balancing category and operating_regime proportions.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(reg):
        for sid, grp in reg.groupby("scenario_id"):
            pipes = list(grp.leak_pipe_id)
            for p in pipes:
                parent[find(f"pipe:{p}")] = find(f"pipe:{pipes[0]}")
            parent[find(f"scn:{sid}")] = find(f"pipe:{pipes[0]}")

    rows = []
    for _, r in meta.iterrows():
        sid = r.scenario_id
        root = find(f"scn:{sid}") if r.n_leaks else f"scn:{sid}"
        rows.append(dict(
            scenario_id=sid,
            category=r.category,
            operating_regime=r.operating_regime if "operating_regime" in meta.columns else "default",
            n_leaks=r.n_leaks,
            leak_pipe_ids=r.leak_pipe_ids,
            group_root=root,
        ))
    m = pd.DataFrame(rows)
    codes = {g: i for i, g in enumerate(sorted(m.group_root.unique()))}
    m["group_id"] = m.group_root.map(codes)
    m["group_size_scenarios"] = m.groupby("group_id").scenario_id.transform("count")

    # Greedy stratified group assignment to train / val / test
    splits_cfg = cfg.get("splits", {})
    ratios = splits_cfg.get("ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    split_names = list(ratios.keys())
    ratio_vec = np.array([ratios[k] for k in split_names], dtype=float)
    ratio_vec /= ratio_vec.sum()
    seed = int(splits_cfg.get("seed", cfg["run"]["master_seed"] + 1))
    rng = np.random.default_rng(seed)

    total_n = len(m)
    target_total = {k: ratio_vec[i] * total_n for i, k in enumerate(split_names)}
    cat_totals = m["category"].value_counts().to_dict()
    reg_totals = m["operating_regime"].value_counts().to_dict()

    # Process larger groups first (with seeded tie-breaking) so multi-scenario groups stay balanced
    groups = []
    for gid, grp in m.groupby("group_id"):
        groups.append((len(grp), float(rng.random()), gid, grp))
    groups.sort(key=lambda x: (-x[0], x[1]))

    cur_total = {k: 0 for k in split_names}
    cur_cat = {k: {} for k in split_names}
    cur_reg = {k: {} for k in split_names}
    gid_to_split = {}

    for gsize, _, gid, grp in groups:
        g_cats = grp["category"].value_counts().to_dict()
        g_regs = grp["operating_regime"].value_counts().to_dict()
        best_split = split_names[0]
        best_score = float("inf")
        for s_name, s_ratio in zip(split_names, ratio_vec):
            # Post-assignment fill ratio: keeps train/val/test proportional to target ratios
            post_fill = (cur_total[s_name] + gsize) / max(target_total[s_name], 1.0)
            over_pen = max(0.0, post_fill - 1.0) * 5.0
            cat_fill_err = sum(
                (((cur_cat[s_name].get(c, 0) + cnt) / max(s_ratio * cat_totals[c], 1.0)) - post_fill) ** 2
                for c, cnt in g_cats.items()
            )
            reg_fill_err = sum(
                (((cur_reg[s_name].get(rg, 0) + cnt) / max(s_ratio * reg_totals[rg], 1.0)) - post_fill) ** 2
                for rg, cnt in g_regs.items()
            )
            score = post_fill + over_pen + 0.25 * cat_fill_err + 0.15 * reg_fill_err
            if score < best_score:
                best_score = score
                best_split = s_name
        gid_to_split[gid] = best_split
        cur_total[best_split] += gsize
        for c, cnt in g_cats.items():
            cur_cat[best_split][c] = cur_cat[best_split].get(c, 0) + cnt
        for rg, cnt in g_regs.items():
            cur_reg[best_split][rg] = cur_reg[best_split].get(rg, 0) + cnt

    m["split"] = m["group_id"].map(gid_to_split)
    return m.drop(columns="group_root")
