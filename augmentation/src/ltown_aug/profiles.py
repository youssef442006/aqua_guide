"""Leak orifice-area profiles (fraction of final area vs time)."""
from __future__ import annotations

import numpy as np


def area_fraction(t_s, *, onset_s: float, leak_type: str, growth_s: float = 0.0, end_s: float | None = None):
    """Fraction (0..1) of the final leak area at times ``t_s`` (seconds from the start of the recorded window).

    abrupt : 0 before onset, 1 from onset on.
    gradual: (t-onset)/growth squared, clipped to [0,1]. Verified against the real BattLeDIM incipient leaks,
             whose rate follows area ~ (t/T)^2 (i.e. the orifice diameter grows linearly) up to the peak time.
    end_s  : optional repair time -> 0 afterwards.
    """
    t = np.asarray(t_s, dtype=float)
    if leak_type == "abrupt":
        f = (t >= onset_s).astype(float)
    elif leak_type == "gradual":
        f = np.clip((t - onset_s) / max(growth_s, 1.0), 0.0, 1.0) ** 2
        f = np.where(t >= onset_s, f, 0.0)
    else:
        raise ValueError(f"unknown leak type {leak_type}")
    if end_s is not None:
        f = np.where(t >= end_s, 0.0, f)
    return f


def active_mask(t_s, *, onset_s: float, end_s: float | None = None):
    """Leak *status* label: True from onset until repair (gradual leaks are 'active' from the start of growth)."""
    t = np.asarray(t_s, dtype=float)
    m = t >= onset_s
    if end_s is not None:
        m &= t < end_s
    return m
