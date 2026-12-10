"""Validation / rejection rules for a simulated scenario."""
from __future__ import annotations

import numpy as np


def validate(res, spec, cfg, *, leak_coeffs_fn, warmup_s: int, n_rows_expected: int, flow_names: list[str], supply_links: list[str]) -> tuple[list[str], dict]:
    """Return (reasons_for_rejection, metrics). Empty reasons => accepted."""
    v = cfg["validation"]
    reasons: list[str] = []
    m: dict = {}
    arrays = dict(pressure=res.pressure, flow=res.flow, level=res.level, leak_flow=res.leak_flow, leak_pressure=res.leak_pressure)
    for k, a in arrays.items():
        if a.size and not np.isfinite(a).all():
            reasons.append(f"non_finite_{k}")
    if len(res.times_s) < n_rows_expected:
        reasons.append(f"too_few_rows({len(res.times_s)}<{n_rows_expected})")
    if reasons:
        return reasons, m
    P, F = res.pressure[:n_rows_expected], res.flow[:n_rows_expected]
    m["min_sensor_pressure_m"] = float(P.min())
    m["max_sensor_pressure_m"] = float(P.max())
    m["min_junction_pressure_m"] = float(res.min_junction_pressure.min())
    m["max_junction_pressure_m"] = float(res.max_junction_pressure.max())
    if m["min_junction_pressure_m"] < v["min_junction_pressure_m"]:
        reasons.append(f"low_pressure({m['min_junction_pressure_m']:.2f}m)")
    if m["max_junction_pressure_m"] > v["max_junction_pressure_m"]:
        reasons.append(f"high_pressure({m['max_junction_pressure_m']:.2f}m)")
    lo, hi = v["tank_level_bounds_m"]
    m["tank_level_min_m"], m["tank_level_max_m"] = float(res.level.min()), float(res.level.max())
    if m["tank_level_min_m"] < lo - 1e-6 or m["tank_level_max_m"] > hi + 1e-6:
        reasons.append("tank_level_out_of_bounds")
    # mass balance (hourly checks, recorded window only)
    sel = res.check_times_s >= warmup_s
    mb = np.abs(res.mass_balance_err[sel])
    sup_idx = [flow_names.index(n) for n in supply_links]
    supply = F[:, sup_idx].sum(1)                       # total reservoir outflow (m3/h)
    m["min_reservoir_supply_m3h"] = float(supply.min())
    if (F[:, sup_idx] < -0.5).any():
        reasons.append("reverse_flow_at_reservoir")
    pump_i = [i for i, n in enumerate(flow_names) if n.startswith("PUMP")]
    if pump_i and (F[:, pump_i] < -1e-3).any():
        reasons.append("negative_pump_flow")
    supply_ref = max(float(np.median(supply)), 1.0)
    m["mass_balance_max_abs_m3h"] = float(mb.max()) if mb.size else float("nan")
    m["mass_balance_max_rel"] = float(mb.max() / supply_ref) if mb.size else float("nan")
    if mb.size and m["mass_balance_max_rel"] > v["max_mass_balance_rel_err"]:
        reasons.append(f"mass_balance({m['mass_balance_max_rel']:.3f})")
    # leak flow consistency: EPANET emitter outflow vs analytic orifice law with the requested (time-varying) coefficient
    if spec["leaks"]:
        t_all = res.times_s[:n_rows_expected].astype(float)
        C = np.array([leak_coeffs_fn(t) for t in t_all])               # [T, n_leaks]  (CMH/m^0.5)
        q_expected = C * np.sqrt(np.maximum(res.leak_pressure[:n_rows_expected], 0.0))
        q_epanet = res.leak_flow[:n_rows_expected]
        denom = max(float(np.abs(q_expected).max()), 1e-9)
        err = float(np.abs(q_epanet - q_expected).max() / denom)
        m["leak_flow_rel_err"] = err
        if err > v["leak_flow_rel_tol"]:
            reasons.append(f"leak_flow_mismatch({err:.3f})")
        if (q_epanet < -1e-6).any():
            reasons.append("negative_leak_flow")
        if (res.leak_pressure[:n_rows_expected] <= 0).any() and (q_expected > 0).any():
            reasons.append("nonpositive_pressure_at_leak_node")
        total_leak = q_epanet.sum(1)
        m["max_total_leak_m3h"] = float(total_leak.max())
        frac = float((total_leak / np.maximum(supply, 1e-6)).max())
        m["max_leak_fraction_of_supply"] = frac
        if frac > v["max_leak_fraction_of_demand"]:
            reasons.append(f"leak_too_large({frac:.2f})")
    return reasons, m
