"""Reproducible scenario sampling. A scenario spec is a plain JSON-serialisable dict."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pandas as pd

from .engine import SQRT_2G  # noqa: F401  (re-export convenience)


def scenario_rng(master_seed: int, index: int, attempt: int = 0) -> np.random.Generator:
    """Deterministic per-scenario RNG, independent of worker count / execution order."""
    return np.random.default_rng(np.random.SeedSequence([master_seed, index, attempt]))


def _u(rng, lo_hi):
    return float(rng.uniform(lo_hi["min"], lo_hi["max"]))


def _draw_range(rng, c):
    """Draw from a ``{min, max}`` range, honouring an optional ``log_uniform`` flag."""
    if c.get("log_uniform", False):
        lo = max(float(c["min"]), 1e-9)
        hi = max(float(c["max"]), lo)
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    return _u(rng, c)


def _draw_diameter(rng, c):
    return _draw_range(rng, c)


def _sample_reference_start(rng, cfg: dict) -> tuple[str, int]:
    """Pick the scenario's calendar start and return ``(iso_string, day_of_year)``.

    ``random_year`` samples a (Monday-aligned) start across the year so the slow seasonal
    envelope varies between scenarios instead of every window looking like week 1.
    """
    run = cfg["run"]
    if str(run.get("reference_start_mode", "fixed")) != "random_year":
        start = pd.Timestamp(run["reference_start"])
        return start.strftime("%Y-%m-%d %H:%M"), int(start.dayofyear)

    year = int(run.get("year", 2018))
    record_days = int(math.ceil(float(run["record_hours"]) / 24.0))
    max_day = max(0, 365 - record_days - 1)
    day = int(rng.integers(0, max_day + 1))
    start = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=day)
    start = start - pd.Timedelta(days=start.weekday())      # Monday: keeps the weekly pattern phase stable
    return start.strftime("%Y-%m-%d %H:%M"), int(start.dayofyear)


def _snap5(seconds: float) -> float:
    return float(round(seconds / 300.0) * 300.0)


def _quota_item(index: int, cfg: dict, items: list[str], probs: list[float], salt: int) -> str:
    """Stratified (low-discrepancy) assignment across scenarios."""
    N = cfg["run"]["n_scenarios"]
    perm = np.random.default_rng(np.random.SeedSequence([cfg["run"]["master_seed"], salt])).permutation(N)
    u = (perm[index % N] + 0.5) / N
    total = float(sum(probs))
    c = 0.0
    for item, p in zip(items, probs):
        c += p / total
        if u < c:
            return item
    return items[-1]


def sample_operating_conditions(rng, cfg, tank_nodes, reservoir_nodes, index: int = 0,
                                reference_doy: int | None = None) -> dict:
    oc = cfg["operating_conditions"]
    warm_steps = int(cfg["run"]["warmup_hours"] * 3600 // cfg["run"]["report_step_s"])
    shift = int(rng.integers(oc["pattern_shift_steps"]["min"], oc["pattern_shift_steps"]["max"] + 1))

    regimes = oc.get("regimes")
    if regimes:
        names = list(regimes.keys())
        probs = [regimes[k]["prob"] for k in names]
        regime_name = _quota_item(index, cfg, names, probs, salt=888)
        r_cfg = regimes[regime_name]
        dem_scale = _u(rng, r_cfg["demand_scale"])
        amp_scale = _u(rng, r_cfg.get("pattern_amplitude_scale", {"min": 1.0, "max": 1.0}))
    else:
        regime_name = "default"
        s = oc["global_demand_scale"]
        dem_scale = float(rng.uniform(s["nominal"] * (1 - s["rel_range"]), s["nominal"] * (1 + s["rel_range"])))
        amp_scale = _u(rng, oc.get("pattern_amplitude_scale", {"min": 1.0, "max": 1.0}))

    # Domain calibration: recenter the demand regimes on the real SCADA clean-week level.
    dem_scale *= float(((cfg.get("calibration") or {}).get("demand_scale", 1.0)) or 1.0)

    comm_scale = _u(rng, oc.get("commercial_demand_scale", {"min": 1.0, "max": 1.0}))
    rough_scale = _u(rng, oc.get("roughness_scale", {"min": 1.0, "max": 1.0}))

    return dict(
        regime=regime_name,
        global_demand_scale=dem_scale,
        commercial_demand_scale=comm_scale,
        pattern_amplitude_scale=amp_scale,
        roughness_scale=rough_scale,
        node_demand_sigma=oc["node_demand_sigma"],
        pattern_noise_sigma=oc["pattern_noise_sigma"],
        pattern_noise_corr_steps=oc["pattern_noise_corr_steps"],
        pattern_shift_steps=shift,
        pattern_roll_steps=warm_steps + shift,
        reservoir_head_offset_m={r: _u(rng, oc["reservoir_head_offset_m"]) for r in reservoir_nodes},
        tank_init_level_m={t: _u(rng, oc["tank_init_level_m"]) for t in tank_nodes},
        noise_seed=int(rng.integers(0, 2 ** 31 - 1)),
        reference_doy=float(reference_doy if reference_doy is not None else 1.0),
        seasonality=dict(oc.get("seasonality") or {}),
    )


def _sample_leak_timing(rng, lc: dict, ltype: str, rec_s: float) -> tuple[float, float, float | None]:
    """Sample (onset_s, growth_s, end_s) with diverse start times, durations, and repairs."""
    min_post_s = float(lc.get("min_post_repair_hours", 6.0)) * 3600.0
    min_dur_s = float(lc.get("min_duration_hours", 6.0)) * 3600.0

    # New regime-aware duration sampling if configured; otherwise fall back to legacy repair_probability
    if "persistent_probability" in lc:
        max_onset_s = min(float(lc["onset_hours"]["max"]) * 3600.0, rec_s - min_dur_s)
        onset_cfg = dict(lc["onset_hours"])
        onset_cfg["min"] = float(onset_cfg["min"]) * 3600.0
        onset_cfg["max"] = max(onset_cfg["min"], max_onset_s)
        onset = _snap5(_draw_range(rng, onset_cfg))
        rem_s = rec_s - onset
        is_persistent = (rng.random() < lc["persistent_probability"]) or (rem_s <= min_dur_s + min_post_s)
        if is_persistent:
            growth = _snap5(_draw_range(rng, lc["gradual_growth_hours"]) * 3600.0) if ltype == "gradual" else 0.0
            return onset, growth, None

        # Repaired / finite-duration leak inside [onset + min_dur_s, rec_s - min_post_s]
        buckets = lc.get("duration_buckets", {
            "short": {"prob": 0.30, "min": 6, "max": 24},
            "medium": {"prob": 0.40, "min": 24, "max": 60},
            "long": {"prob": 0.30, "min": 60, "max": 108},
        })
        b_names = list(buckets.keys())
        b_probs = np.array([buckets[k]["prob"] for k in b_names], dtype=float)
        b_probs /= b_probs.sum()
        b_key = str(rng.choice(b_names, p=b_probs))
        b_cfg = buckets[b_key]
        max_dur_s = max(min_dur_s, rem_s - min_post_s)
        lo_dur_s = min(b_cfg["min"] * 3600.0, max_dur_s)
        hi_dur_s = min(b_cfg["max"] * 3600.0, max_dur_s)
        dur_s = _snap5(_u(rng, {"min": lo_dur_s, "max": max(lo_dur_s, hi_dur_s)}))
        dur_s = max(min_dur_s, min(dur_s, max_dur_s))
        end = _snap5(onset + dur_s)
        if end >= rec_s:
            end = None
        if ltype == "gradual":
            g_lo = min(float(lc["gradual_growth_hours"]["min"]) * 3600.0, 0.7 * dur_s)
            g_hi = min(float(lc["gradual_growth_hours"]["max"]) * 3600.0, 0.85 * dur_s)
            g_cfg = dict(lc["gradual_growth_hours"])
            g_cfg["min"] = max(300.0, g_lo)
            g_cfg["max"] = max(300.0, g_hi)
            growth = _snap5(_draw_range(rng, g_cfg))
        else:
            growth = 0.0
        return onset, growth, end

    # Legacy fallback
    onset = _snap5(_draw_range(rng, lc["onset_hours"]) * 3600.0)
    growth = _snap5(_draw_range(rng, lc["gradual_growth_hours"]) * 3600.0) if ltype == "gradual" else 0.0
    end = None
    if rng.random() < lc["repair_probability"]:
        full_at = onset + growth
        end = _snap5(full_at + _u(rng, {"min": lc["repair_after_hours"]["min"] * 3600, "max": lc["repair_after_hours"]["max"] * 3600}))
        if end >= rec_s:
            end = None
    return onset, growth, end


def _enforce_multi_overlap(rng, leaks: list[dict], lc: dict, rec_s: float) -> None:
    """Force a fraction of multi-leak scenarios to have genuinely coexisting leaks.

    Real BattLeDIM leaks live for weeks/months and overlap each other; independently
    sampled 7-day windows rarely produced true coexistence.  This clusters onset times
    early-to-mid window and keeps most of the leaks alive to the end.
    """
    if len(leaks) < 2:
        return
    prob = float(lc.get("multi_leak_overlap_probability", 0.0) or 0.0)
    if prob <= 0.0 or rng.random() >= prob:
        return

    start = _snap5(float(rng.uniform(0.05 * rec_s, 0.45 * rec_s)))
    spread_s = float(lc.get("multi_leak_overlap_spread_hours", 48.0) or 48.0) * 3600.0
    persist_p = float(lc.get("multi_leak_overlap_persistent_probability", 0.75) or 0.75)

    for lk in leaks:
        lk["onset_s"] = _snap5(min(rec_s - 1800.0, start + float(rng.uniform(0.0, max(spread_s, 300.0)))))
        if rng.random() < persist_p:
            lk["end_s"] = None
        else:
            dur = _snap5(float(rng.uniform(0.3 * rec_s, 0.9 * rec_s)))
            lk["end_s"] = min(rec_s - 300.0, lk["onset_s"] + max(dur, 3600.0))
        if lk["leak_type"] == "gradual":
            remaining = (lk["end_s"] - lk["onset_s"]) if lk["end_s"] is not None else (rec_s - lk["onset_s"])
            lk["growth_s"] = min(max(float(lk["growth_s"]), 300.0), max(300.0, 0.85 * remaining))


def sample_leaks(
    rng,
    cfg,
    candidates: list[str],
    graph: nx.Graph,
    link_ends: dict,
    n_leaks: int,
    area_c_candidates: list[str] | None = None,
    scenario_index: int = 0,
) -> list[dict]:
    lc = cfg["leaks"]
    rec = cfg["run"]["record_hours"] * 3600.0
    chosen: list[str] = []
    tries = 0
    area_c_prob = float(lc.get("area_c_first_leak_prob", 0.0) or 0.0)
    want_area_c = bool(area_c_candidates) and n_leaks > 0 and (rng.random() < area_c_prob)

    # Coverage-aware pipe selection: walk a global seeded permutation with a stride so
    # scenarios use mostly disjoint pipes (small leak-safe groups) while still covering
    # the whole candidate set over a full run.
    coverage_mode = str(lc.get("coverage_mode", "random"))
    perm = None
    cursor = 0
    if coverage_mode == "stratified" and candidates:
        perm = np.random.default_rng(
            np.random.SeedSequence([cfg["run"]["master_seed"], 4242])
        ).permutation(len(candidates))
        stride = max(1, int(lc.get("coverage_stride", 7) or 7))
        cursor = (int(scenario_index) * stride) % len(candidates)

    while len(chosen) < n_leaks and tries < 2000:
        tries += 1
        if want_area_c and len(chosen) == 0:
            p = area_c_candidates[int(rng.integers(len(area_c_candidates)))]
        elif perm is not None:
            p = candidates[int(perm[cursor % len(perm)])]
            cursor += 1
        else:
            p = candidates[int(rng.integers(len(candidates)))]
        if p in chosen:
            continue
        ok = True
        for q in chosen:     # multi-leak: keep leaks topologically separated (avoid near-duplicate leaks)
            dist = min(nx.shortest_path_length(graph, a, b) for a in link_ends[p] for b in link_ends[q])
            if dist < lc["min_separation_hops"]:
                ok = False
                break
        if ok:
            chosen.append(p)
    if len(chosen) < n_leaks:
        raise RuntimeError("could not place leaks with the requested separation")

    types, probs = zip(*lc["types"].items())
    type_probs = np.array(probs, dtype=float) / sum(probs)
    out = []
    for p in chosen:
        ltype = str(rng.choice(types, p=type_probs))
        d = _draw_diameter(rng, lc["diameter_m"])
        cd = _u(rng, lc["discharge_coeff"])
        onset, growth, end = _sample_leak_timing(rng, lc, ltype, rec)
        out.append(dict(
            pipe_id=p,
            split_fraction=lc["split_fraction"],
            leak_type=ltype,
            diameter_m=d,
            discharge_coeff=cd,
            area_m2=math.pi * d ** 2 / 4,
            onset_s=onset,
            growth_s=growth,
            end_s=end,
        ))
    _enforce_multi_overlap(rng, out, lc, rec)
    return out


def sample_scenario(
    index: int,
    attempt: int,
    cfg: dict,
    candidates,
    graph,
    link_ends,
    tank_nodes,
    reservoir_nodes,
    area_c_candidates=None,
) -> dict:
    rng = scenario_rng(cfg["run"]["master_seed"], index, attempt)
    ref_start, ref_doy = _sample_reference_start(rng, cfg)
    mix = cfg["scenario_mix"]
    cats = ["normal", "single_leak", "multi_leak"]
    cat = _quota_category(index, cfg, cats)
    n = {"normal": 0, "single_leak": 1,
         "multi_leak": int(rng.integers(mix["multi_leak_count"]["min"], mix["multi_leak_count"]["max"] + 1))}[cat]
    spec = dict(
        scenario_id=f"S{index:06d}", index=index, attempt=attempt, category=cat, n_leaks=n,
        master_seed=cfg["run"]["master_seed"],
        reference_start=ref_start,
        operating_conditions=sample_operating_conditions(rng, cfg, tank_nodes, reservoir_nodes,
                                                          index=index, reference_doy=ref_doy),
        leaks=sample_leaks(rng, cfg, candidates, graph, link_ends, n,
                           area_c_candidates=area_c_candidates, scenario_index=index) if n else [],
    )
    return spec


def _quota_category(index: int, cfg: dict, cats) -> str:
    """Stratified (low-discrepancy) assignment: scenario i gets the category whose cumulative share covers (i+0.5)/N."""
    mix = cfg["scenario_mix"]
    return _quota_item(index, cfg, list(cats), [mix[c] for c in cats], salt=777)
