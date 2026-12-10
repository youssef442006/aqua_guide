"""Stepwise EPANET 2.2 hydraulic engine (via the toolkit bundled with WNTR).

Why stepwise instead of ``wntr.sim.EpanetSimulator``?
  * EPANET's emitter coefficient can be changed *between* hydraulic steps, which lets us
    represent leaks whose orifice area grows over time (gradual/incipient leaks).
    ``EpanetSimulator`` only supports constant emitters; ``WNTRSimulator`` leaks have a
    constant area and are ~100x slower.
  * A leak is modelled as an emitter  q = C * p^0.5  with  C = Cd * A * sqrt(2 g)  (orifice law),
    converted to the INP flow units (CMH, pressure in m).
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
from wntr.epanet import toolkit as tk

# EPANET 2.2 toolkit parameter codes
# Note: EN_TANKLEVEL (8) returns the static *initial* tank level input parameter, NOT the
# simulated dynamic water level. For tanks, EN_PRESSURE (11) returns (Head - Elevation),
# which is the live simulated water level (verified against EpanetSimulator to < 1e-5 m).
EN_EMITTER, EN_INITLEVEL, EN_DEMAND, EN_HEAD, EN_PRESSURE = 3, 8, 9, 10, 11
EN_FLOW = 8
G = 9.80665
# EPANET 2.2 quirk (verified on L-TOWN): setting an emitter coefficient back to exactly 0 *during* a run leaves a stale,
# slowly-decaying "ghost" emitter flow. Leaks that are "off" therefore use this tiny positive floor instead
# (1e-6 CMH/m^0.5 -> ~1e-5 m3/h at 50 m head, hydraulically negligible); labels report exact 0 when the leak is off.
EMITTER_FLOOR = 1e-6
SQRT_2G = math.sqrt(2.0 * G)


def emitter_coeff_cmh(area_m2: float, cd: float) -> float:
    """Emitter coefficient in CMH / m^0.5 for an orifice of area ``area_m2`` (m^2)."""
    return 3600.0 * cd * area_m2 * SQRT_2G


class HydraulicError(RuntimeError):
    """Raised when EPANET itself fails (error code > 100) for a scenario."""


@dataclass
class HydraulicResult:
    times_s: np.ndarray                     # recorded times (s since sim start, multiples of report step)
    pressure: np.ndarray                    # [T, n_pressure_sensors]  (m)
    flow: np.ndarray                        # [T, n_flow_sensors]      (m3/h)
    level: np.ndarray                       # [T, n_level_nodes]       (m)
    leak_flow: np.ndarray                   # [T, n_leaks]  actual emitter outflow (m3/h), from EPANET
    leak_pressure: np.ndarray               # [T, n_leaks]  pressure head at leak node (m)
    check_times_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    min_junction_pressure: np.ndarray = field(default_factory=lambda: np.zeros(0))   # at check times
    max_junction_pressure: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mass_balance_err: np.ndarray = field(default_factory=lambda: np.zeros(0))        # m3/h, at check times
    n_hyd_steps: int = 0
    warnings: list = field(default_factory=list)


def run_hydraulics(
    inp_path: str,
    *,
    pressure_nodes: list[str],
    flow_links: list[str],
    level_nodes: list[str],
    junction_names: list[str],
    reservoir_links: list[str],
    tank_node: str | None,
    leak_nodes: list[str],
    leak_coeff_fn=None,           # callable(t_s) -> np.ndarray[n_leaks] emitter coefficient (CMH/m^0.5)
    report_step_s: int = 300,
    record_from_s: int = 0,
    check_every_steps: int = 12,
) -> HydraulicResult:
    """Run an extended-period simulation and record sensor values at report-step multiples.

    Intermediate (control-triggered) hydraulic steps are solved but not recorded.
    """
    tmpdir = tempfile.mkdtemp(prefix="ltown_epanet_")
    en = tk.ENepanet(inpfile=inp_path, rptfile=os.path.join(tmpdir, "r.rpt"),
                     binfile=os.path.join(tmpdir, "r.bin"))
    try:
        en.ENopen()
        idx_n = lambda names: [en.ENgetnodeindex(n) for n in names]
        p_idx = idx_n(pressure_nodes)
        l_idx = idx_n(level_nodes)
        leak_idx = idx_n(leak_nodes)
        j_idx = idx_n(junction_names)
        f_idx = [en.ENgetlinkindex(n) for n in flow_links]
        r_idx = [en.ENgetlinkindex(n) for n in reservoir_links]
        tank_idx = en.ENgetnodeindex(tank_node) if tank_node else None

        def set_leaks(t):
            if leak_idx and leak_coeff_fn is not None:
                for i, c in zip(leak_idx, leak_coeff_fn(t)):
                    en.ENsetnodevalue(i, EN_EMITTER, max(float(c), EMITTER_FLOOR))

        rec_t, rec_p, rec_f, rec_l, rec_lf, rec_lp = [], [], [], [], [], []
        chk_t, chk_min, chk_max, chk_mb = [], [], [], []
        step_counter = 0
        n_steps = 0
        en.ENopenH()
        en.ENinitH(0)
        t = 0
        set_leaks(0)
        while True:
            t = en.ENrunH()
            n_steps += 1
            if t % report_step_s == 0 and t >= record_from_s:
                rec_t.append(t)
                rec_p.append([en.ENgetnodevalue(i, EN_PRESSURE) for i in p_idx])
                rec_f.append([en.ENgetlinkvalue(i, EN_FLOW) for i in f_idx])
                rec_l.append([en.ENgetnodevalue(i, EN_PRESSURE) for i in l_idx])
                rec_lf.append([en.ENgetnodevalue(i, EN_DEMAND) for i in leak_idx])
                rec_lp.append([en.ENgetnodevalue(i, EN_PRESSURE) for i in leak_idx])
                if step_counter % check_every_steps == 0:
                    pj = np.array([en.ENgetnodevalue(i, EN_PRESSURE) for i in j_idx])
                    chk_t.append(t); chk_min.append(pj.min()); chk_max.append(pj.max())
                    # Global mass balance: reservoir outflow = junction demand (incl. leaks) + net tank inflow
                    dem = sum(en.ENgetnodevalue(i, EN_DEMAND) for i in j_idx)
                    supply = sum(en.ENgetlinkvalue(i, EN_FLOW) for i in r_idx)
                    tank_dem = en.ENgetnodevalue(tank_idx, EN_DEMAND) if tank_idx else 0.0
                    # Verified empirically on L-TOWN: EN_DEMAND of a tank = its NET INFLOW (positive when filling),
                    # so  reservoir outflow = sum(junction demand incl. leaks) + tank net inflow.
                    chk_mb.append(supply - dem - tank_dem)
                step_counter += 1
            tstep = en.ENnextH()
            if tstep <= 0:
                break
            set_leaks(t + tstep)
        en.ENcloseH()
        return HydraulicResult(
            times_s=np.array(rec_t), pressure=np.array(rec_p), flow=np.array(rec_f),
            level=np.array(rec_l), leak_flow=np.array(rec_lf).reshape(len(rec_t), len(leak_idx)),
            leak_pressure=np.array(rec_lp).reshape(len(rec_t), len(leak_idx)),
            check_times_s=np.array(chk_t), min_junction_pressure=np.array(chk_min),
            max_junction_pressure=np.array(chk_max), mass_balance_err=np.array(chk_mb),
            n_hyd_steps=n_steps,
        )
    except Exception as exc:  # EPANET errors surface as exceptions from the wrapper
        raise HydraulicError(str(exc)) from exc
    finally:
        try:
            en.ENclose()
        except Exception:
            pass
        for f in os.listdir(tmpdir):
            try:
                os.remove(os.path.join(tmpdir, f))
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
