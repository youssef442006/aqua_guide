"""SCADA realism post-processing and leak-label alignment.

The hydraulic engine is deterministic and noise-free.  Real BattLeDIM SCADA data is
quantised, noisy, occasionally missing, and its binary leak labels start only when a
leak becomes detectable (not at the physical orifice onset).  This module adds those
effects *after* simulation, so the hydraulic audit (mass balance, emitter law) still
runs on clean arrays.

Public functions
----------------
``apply_scada``             clean DataFrame -> (SCADA DataFrame, availability mask, dropout records)
``apply_detection_labels``  clean labels    -> detection-aligned labels + per-row targets
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_PREFIXES = ("P_", "Q_", "L_")
PREFIX_TO_GROUP = {"P_": "pressure", "Q_": "flow", "L_": "level"}


def sensor_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return ``{prefix: [columns]}`` for the three SCADA sensor families."""
    return {p: [c for c in df.columns if c.startswith(p)] for p in SENSOR_PREFIXES}


def _ar1_noise(rng: np.random.Generator, n: int, k: int, std: float, phi: float) -> np.ndarray:
    """Independent AR(1) noise per column with stationary standard deviation ``std``.

    Real SCADA noise is temporally correlated; a white-noise-only model overstates the
    high-frequency content.  ``phi`` is the one-step autocorrelation (0 -> white noise).
    """
    if n <= 0 or k <= 0 or std <= 0.0:
        return np.zeros((max(n, 0), max(k, 0)))
    eps = rng.normal(0.0, std, size=(n, k))
    phi = float(np.clip(phi, 0.0, 0.9999))
    if phi <= 0.0:
        return eps
    x = np.empty((n, k), dtype=float)
    x[0] = eps[0]
    a = np.sqrt(max(0.0, 1.0 - phi * phi))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + a * eps[t]
    return x


def _dropout_mask(rng: np.random.Generator, n: int, rate: float, lo: int, hi: int) -> np.ndarray:
    """Boolean mask (True = observed) with contiguous missing episodes covering ~``rate`` of rows."""
    mask = np.ones(n, dtype=bool)
    if n <= 0 or rate <= 0.0:
        return mask
    lo = max(1, int(lo))
    hi = max(lo, int(hi))
    target = int(round(rate * n))
    got = 0
    guard = 0
    max_guard = target * 20 + 200
    while got < target and guard < max_guard:
        guard += 1
        start = int(rng.integers(0, n))
        length = int(rng.integers(lo, hi + 1))
        end = min(n, start + length)
        newly = int((~mask[start:end]).sum())
        if newly == 0:
            continue
        mask[start:end] = False
        got += newly
    return mask


def _episodes(mask: np.ndarray, sensor: str, steps: np.ndarray | None) -> list[dict]:
    """Contiguous ``False`` runs of a mask -> dropout records."""
    out: list[dict] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            i += 1
            continue
        j = i
        while j < n and not mask[j]:
            j += 1
        rec = dict(sensor=sensor, n_steps=int(j - i))
        if steps is not None and len(steps) > i:
            rec["start_step"] = int(steps[i])
        out.append(rec)
        i = j
    return out


def apply_scada(df: pd.DataFrame, cfg: dict, seed: int):
    """Add measurement noise, quantisation and sensor dropouts to a clean scenario table.

    Parameters
    ----------
    df : scenario DataFrame with ``P_*``, ``Q_*``, ``L_*`` columns.
    cfg : the ``scada`` config block (``enabled`` plus per-family settings).
    seed : deterministic seed for this scenario.

    Returns
    -------
    scada_df : copy of ``df`` with noisy/quantised values and ``NaN`` where dropped.
    mask_df  : one row per step with ``True`` where each sensor value is observed
               (``None`` when SCADA post-processing is disabled).
    records  : list of dropout episodes (``sensor``, ``start_step``, ``n_steps``).
    """
    if not cfg or not bool(cfg.get("enabled", False)):
        return df.copy(), None, []

    rng = np.random.default_rng([int(seed), 911])
    out = df.copy()
    cols_by_prefix = sensor_columns(df)
    all_sensor_cols = [c for cols in cols_by_prefix.values() for c in cols]

    key_cols = [c for c in ("scenario_id", "timestamp", "step") if c in df.columns]
    mask_df = df[key_cols].copy()
    for c in all_sensor_cols:
        mask_df[c] = True

    records: list[dict] = []
    n = len(df)
    steps = df["step"].to_numpy() if "step" in df.columns else None
    global_q = float(cfg.get("quantization", 0.0) or 0.0)

    defaults = dict(
        noise_std=0.0,
        noise_phi=0.9,
        multiplicative_std=0.0,
        bias=0.0,
        quantization=global_q,
        dropout_rate=0.0,
        dropout_min_steps=1,
        dropout_max_steps=24,
    )

    for prefix, group in PREFIX_TO_GROUP.items():
        cols = cols_by_prefix[prefix]
        if not cols:
            continue
        g = dict(defaults)
        g.update(cfg.get(group, {}) or {})

        vals = out[cols].to_numpy(dtype=float)

        std = float(g.get("noise_std", 0.0) or 0.0)
        if std > 0.0:
            vals = vals + _ar1_noise(rng, n, len(cols), std, float(g.get("noise_phi", 0.9) or 0.0))

        mstd = float(g.get("multiplicative_std", 0.0) or 0.0)
        if mstd > 0.0:
            vals = vals * (1.0 + rng.normal(0.0, mstd, size=(n, len(cols))))

        bias = float(g.get("bias", 0.0) or 0.0)
        if bias != 0.0:
            vals = vals + bias

        q = float(g.get("quantization", 0.0) or 0.0)
        if q > 0.0:
            vals = np.round(vals / q) * q

        rate = float(g.get("dropout_rate", 0.0) or 0.0)
        if rate > 0.0:
            lo = int(g.get("dropout_min_steps", 1))
            hi = int(g.get("dropout_max_steps", 24))
            for j, c in enumerate(cols):
                m = _dropout_mask(rng, n, rate, lo, hi)
                if not m.all():
                    mask_df[c] = m
                    vals[~m, j] = np.nan
                    records.extend(_episodes(m, c, steps))

        out[cols] = vals

    return out, mask_df, records


def apply_detection_labels(
    labels: pd.DataFrame | None,
    cfg: dict,
    df: pd.DataFrame,
    *,
    time_step_s: float = 300.0,
) -> tuple[pd.DataFrame | None, dict]:
    """Rewrite physical leak labels into *detection-aligned* labels.

    A leak is labelled positive only once its simulated leak rate exceeds
    ``leak_rate_threshold_m3h`` for ``confirm_steps`` consecutive samples.  This mirrors
    BattLeDIM, whose labels start when a leak becomes observable rather than at the
    physical orifice onset (measured median lag ~22 h, up to ~68 h).

    Adds ``leak_detectable`` to the long label table and
    ``leak_status_aligned`` / ``n_detectable_leaks`` to the scenario table.
    """
    cfg = cfg or {}
    enabled = bool(cfg.get("enabled", True))
    threshold = float(cfg.get("leak_rate_threshold_m3h", 0.0) or 0.0)
    confirm = max(1, int(cfg.get("confirm_steps", 1) or 1))
    grace_steps = int(round(float(cfg.get("grace_hours", 0.0) or 0.0) * 3600.0 / max(time_step_s, 1.0)))

    info: dict[str, dict] = {}

    if not enabled:
        if "leak_status_aligned" not in df.columns:
            df["leak_status_aligned"] = df["leak_status"] if "leak_status" in df.columns else False
        if "n_detectable_leaks" not in df.columns:
            df["n_detectable_leaks"] = df["n_active_leaks"] if "n_active_leaks" in df.columns else 0
        return labels, info

    if labels is None or len(labels) == 0:
        df["leak_status_aligned"] = False
        df["n_detectable_leaks"] = 0
        return labels, info

    labels = labels.copy()
    labels["leak_detectable"] = False

    for pid, g in labels.groupby("leak_pipe_id", sort=False):
        idx = g.index
        rate = g["leak_rate_m3h"].to_numpy(dtype=float)
        active = g["leak_active"].to_numpy(dtype=bool) if "leak_active" in g.columns else np.ones(len(g), dtype=bool)

        if threshold > 0.0:
            det = rate >= threshold
        else:
            det = active.copy()

        if confirm > 1:
            # Causal confirmation: positive only after ``confirm`` consecutive exceedances.
            run = 0
            confirmed = np.zeros(len(det), dtype=bool)
            for i, flag in enumerate(det):
                run = run + 1 if flag else 0
                confirmed[i] = run >= confirm
            det = confirmed

        # Latch: once a leak has been detected it stays labelled until it is repaired, so a
        # rate hovering around the threshold does not produce flickering positives.
        if det.any():
            det[int(np.argmax(det)):] = True

        if grace_steps > 0:
            if grace_steps < len(det):
                det = np.concatenate([np.zeros(grace_steps, dtype=bool), det[:-grace_steps]])
            else:
                det = np.zeros(len(det), dtype=bool)

        # A detection cannot start before the physical leak exists.
        det = det & active
        labels.loc[idx, "leak_detectable"] = det

        steps = g["step"].to_numpy() if "step" in g.columns else np.arange(len(g))
        onset_t = g["leak_onset_time"].iloc[0] if "leak_onset_time" in g.columns else None
        rec_start = df["timestamp"].iloc[0] if "timestamp" in df.columns else None
        onset_h = None
        if onset_t is not None and rec_start is not None:
            onset_h = float((pd.Timestamp(onset_t) - pd.Timestamp(rec_start)).total_seconds() / 3600.0)

        if det.any():
            first = int(np.argmax(det))
            det_step = int(steps[first])
            det_h = float(det_step) * float(time_step_s) / 3600.0
            lag_h = (det_h - onset_h) if onset_h is not None else None
        else:
            det_step = None
            det_h = None
            lag_h = None

        info[str(pid)] = dict(
            detection_onset_step=det_step,
            detection_onset_h=det_h,
            detection_lag_h=lag_h,
            detectable_fraction=float(det.mean()),
            detectable_hours=float(det.sum()) * float(time_step_s) / 3600.0,
        )

    agg = labels.groupby("step")["leak_detectable"].sum()
    n_det = agg.reindex(df["step"]).fillna(0).astype(int).to_numpy() if "step" in df.columns else np.zeros(len(df), dtype=int)
    df["n_detectable_leaks"] = n_det
    df["leak_status_aligned"] = n_det > 0
    return labels, info
