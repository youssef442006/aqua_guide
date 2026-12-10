"""Network model helpers: loading, sensor mapping, candidate pipes, scenario application."""
from __future__ import annotations

import os
from dataclasses import dataclass

import networkx as nx
import numpy as np
import wntr
from wntr.morph import split_pipe

LEAK_NODE_PREFIX = "LEAKN_"
LEAK_PIPE_SUFFIX = "_LEAKB"


@dataclass
class SensorMap:
    pressure_nodes: list[str]
    flow_links: list[str]
    level_nodes: list[str]


def load_base_model(inp_path: str, hydraulics: dict | None = None) -> wntr.network.WaterNetworkModel:
    """Load the INP. ``hydraulics`` may override solver numerics (accuracy/trials) -- NOT model parameters.

    The original INP uses Accuracy=0.01 (1 % of total flow), which is loose enough to leave stale emitter flow when a
    leak changes mid-run and gives up to 1.5 % mass-balance error; we default to a much tighter tolerance."""
    wn = wntr.network.WaterNetworkModel(inp_path)
    if hydraulics:
        wn.options.hydraulic.accuracy = hydraulics["accuracy"]
        wn.options.hydraulic.trials = hydraulics["trials"]
    return wn


def verify_sensors(wn, pressure, flow, level) -> SensorMap:
    """Fail loudly if a configured sensor does not exist in the INP with the expected element type."""
    bad = [n for n in pressure if n not in wn.junction_name_list]
    if bad:
        raise ValueError(f"Pressure sensors not junctions in INP: {bad}")
    badf = [l for l in flow if l not in wn.link_name_list]
    if badf:
        raise ValueError(f"Flow sensors not links in INP: {badf}")
    badl = [n for n in level if n not in wn.tank_name_list]
    if badl:
        raise ValueError(f"Level sensors not tanks in INP: {badl}")
    return SensorMap(list(pressure), list(flow), list(level))


def candidate_leak_pipes(wn, sensors: SensorMap, exclude: set[str], min_length_m: float = 5.0) -> list[str]:
    """Valid leak pipes: real pipes (no pumps/valves), open, not flow-sensor pipes, not reserved/excluded,
    not touching a reservoir/tank, and long enough to host a mid-pipe leak node."""
    special = set(wn.reservoir_name_list) | set(wn.tank_name_list)
    out = []
    for name, p in wn.pipes():
        if name in exclude or name in sensors.flow_links:
            continue
        if p.start_node_name in special or p.end_node_name in special:
            continue
        if p.length < min_length_m:
            continue
        out.append(name)
    return sorted(out)


def pipe_graph(wn) -> nx.Graph:
    g = nx.Graph()
    for name, l in wn.links():
        g.add_edge(l.start_node_name, l.end_node_name, link=name)
    return g


def area_c_candidate_pipes(wn, candidates: list[str], anchor_node: str = "n215") -> list[str]:
    """Return candidate pipes inside the PRV-isolated zone containing ``anchor_node`` (Area C for n215)."""
    if anchor_node not in wn.node_name_list:
        return []
    g = pipe_graph(wn)
    for _, v in wn.valves():
        if g.has_edge(v.start_node_name, v.end_node_name):
            g.remove_edge(v.start_node_name, v.end_node_name)
    zone_nodes = nx.node_connected_component(g, anchor_node)
    cand_set = set(candidates)
    out = []
    for name, p in wn.pipes():
        if name in cand_set and p.start_node_name in zone_nodes and p.end_node_name in zone_nodes:
            out.append(name)
    return sorted(out)


def _slow_seasonal_factor(oc: dict, n_steps: int, dt_s: float) -> np.ndarray | None:
    """Slow multiplicative demand envelope over the whole simulation window.

    The INP demand pattern is a single repeated week.  For multi-week scenarios that makes
    every week identical, which is unrealistic.  This returns a per-step factor combining
    (a) a yearly seasonal cosine anchored to the scenario's reference day-of-year and
    (b) a smooth log-normal AR(1) process (weather / demand regime drift).

    Returns ``None`` when seasonality is disabled (keeps the original weekly-only behaviour).
    """
    sc = oc.get("seasonality") or {}
    if not sc.get("enabled", False) or n_steps <= 0:
        return None

    n_steps = int(n_steps)
    dt_s = float(dt_s) if dt_s else 300.0
    t_days = np.arange(n_steps, dtype=float) * dt_s / 86400.0
    f = np.ones(n_steps, dtype=float)

    amp = float(sc.get("amplitude", 0.0) or 0.0)
    if amp != 0.0:
        period_days = max(float(sc.get("period_days", 365.25)), 1.0)
        peak_doy = float(sc.get("peak_doy", 196.0))
        base_doy = float(oc.get("reference_doy", 1.0))
        doy = base_doy + t_days
        # cosine -> +amp at the seasonal peak, -amp half a year away
        f *= 1.0 + amp * np.cos(2.0 * np.pi * (doy - peak_doy) / period_days)

    sigma = float(sc.get("week_to_week_sigma", 0.0) or 0.0)
    if sigma > 0.0:
        corr_h = max(float(sc.get("corr_hours", 120.0)), 1.0)
        n_days = int(np.ceil(n_steps * dt_s / 86400.0)) + 2
        phi = float(np.exp(-24.0 / corr_h))
        day_rng = np.random.default_rng(int(oc["noise_seed"]) + 1)
        e = day_rng.normal(0.0, sigma, size=n_days)
        x = np.empty(n_days, dtype=float)
        x[0] = e[0]
        a = np.sqrt(max(0.0, 1.0 - phi * phi))
        for k in range(1, n_days):
            x[k] = phi * x[k - 1] + a * e[k]
        knots = np.arange(n_days, dtype=float)
        f *= np.exp(np.interp(t_days, knots, x) - 0.5 * sigma ** 2)
    return f


def apply_operating_conditions(wn, oc: dict, n_steps: int | None = None, dt_s: float = 300.0) -> None:
    """Mutate ``wn`` in place from a compact, JSON-serialisable operating-condition spec.

    Per-junction factors and pattern noise are regenerated deterministically from ``oc['noise_seed']`` so the
    metadata stays small yet every scenario is exactly reproducible.

    When ``n_steps`` is given, the weekly pattern is expanded to a full length-``n_steps``
    pattern (instead of EPANET repeating the week) and modulated by the slow seasonal
    envelope from :func:`_slow_seasonal_factor`.  This makes multi-week windows non-repetitive.
    """
    rng = np.random.default_rng(oc["noise_seed"])
    sig = oc["node_demand_sigma"]
    comm_scale = float(oc.get("commercial_demand_scale", 1.0))
    for name in sorted(wn.junction_name_list):            # sorted -> deterministic draw order
        f = oc["global_demand_scale"] * float(np.exp(rng.normal(-0.5 * sig ** 2, sig)))
        for d in wn.get_node(name).demand_timeseries_list:
            cat_mult = comm_scale if (getattr(d, "pattern_name", "") or "").lower().endswith("commercial") else 1.0
            d.base_value = d.base_value * f * cat_mult
    phi = float(np.exp(-1.0 / oc["pattern_noise_corr_steps"]))
    amp = float(oc.get("pattern_amplitude_scale", 1.0))
    slow = _slow_seasonal_factor(oc, int(n_steps), dt_s) if n_steps else None
    n_steps_i = int(n_steps) if n_steps else 0

    for pname in sorted(wn.pattern_name_list):
        m = np.asarray(wn.get_pattern(pname).multipliers, dtype=float)
        if len(m) > 1:                                      # skip the constant (length-1) industrial pattern
            if amp != 1.0:
                m_mean = float(m.mean())
                m = np.maximum(m_mean + amp * (m - m_mean), 0.05)
            x = np.empty(len(m)); x[0] = rng.normal()
            for k in range(1, len(m)):
                x[k] = phi * x[k - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
            m = m * np.exp(oc["pattern_noise_sigma"] * x - 0.5 * oc["pattern_noise_sigma"] ** 2)
            if n_steps_i:
                # Expand the weekly pattern to the full simulation length.  The offset keeps
                # the existing convention: the *recorded* window starts at pattern phase 0
                # (shifted by ``pattern_shift_steps``), same as the old np.roll() behaviour.
                idx = (np.arange(n_steps_i) - int(oc["pattern_roll_steps"])) % len(m)
                m = m[idx]
                if slow is not None:
                    m = m * slow
            else:
                m = np.roll(m, oc["pattern_roll_steps"])    # warm-up alignment + random +/- shift
        wn.get_pattern(pname).multipliers = m
    r_mult = float(oc.get("roughness_scale", 1.0))
    if r_mult != 1.0:
        for _, pipe in wn.pipes():
            pipe.roughness = pipe.roughness * r_mult
    for rname, dh in oc["reservoir_head_offset_m"].items():
        r = wn.get_node(rname)
        r.base_head = r.base_head + dh
    for tname, lvl in oc["tank_init_level_m"].items():
        wn.get_node(tname).init_level = lvl


def inject_leak_nodes(wn, leaks: list[dict]):
    """Split each leak pipe at ``split_fraction`` and create a zero-demand junction to host the emitter.
    Returns (wn_new, leak_node_names). Hydraulically neutral until the emitter is activated."""
    nodes = []
    for lk in leaks:
        node = LEAK_NODE_PREFIX + lk["pipe_id"]
        split_pipe(wn, lk["pipe_id"], lk["pipe_id"] + LEAK_PIPE_SUFFIX, node,
                   add_pipe_at_end=True, split_at_point=lk.get("split_fraction", 0.5), return_copy=False)
        lk["node_id"] = node
        nodes.append(node)
    return nodes


def write_inp(wn, path: str) -> None:
    wntr.network.write_inpfile(wn, path, units="CMH", version=2.2)
