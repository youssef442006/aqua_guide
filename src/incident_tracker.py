"""
AquaGuard AI — Network-Agnostic Active Incident Tracker
Prevents duplicate alarms for an already-open, unrepaired leak in the same zone,
while still allowing immediate alarms for new leaks in other zones.
Works on any network scale (uses relative % of network bounding-box diagonal).
"""
import numpy as np
import pandas as pd


class IncidentTracker:
    def __init__(
        self,
        network_span_m,
        zone_radius_frac=0.22,
        recovery_hours=24.0,
        recovery_thr=0.45,
        max_ttl_days=21.0,
        min_gap_hours=6.0,
    ):
        self.zone_radius_m = float(network_span_m) * zone_radius_frac
        self.recovery_td = pd.Timedelta(hours=recovery_hours)
        self.recovery_thr = recovery_thr
        self.max_ttl_td = pd.Timedelta(days=max_ttl_days)
        self.min_gap_td = pd.Timedelta(hours=min_gap_hours)

    def filter_alarms(self, timestamps, scores, pred_xy_m, thr, consec=12):
        """
        Convert continuous (scores, pred_xy_m) stream into deduplicated incident alarms.
        An open incident suppresses repeat triggers within `zone_radius_m` until either:
          - score stays < recovery_thr for `recovery_hours` (auto-resolved), OR
          - `max_ttl_days` elapses (re-escalation for un-repaired growing leaks).
        Triggers outside `zone_radius_m` from all active incidents fire immediately.
        """
        s_ser = pd.Series(scores, index=timestamps)
        sust_high = (s_ser > thr).rolling(consec).sum() >= consec
        sust_low = (s_ser < self.recovery_thr).rolling(int(self.recovery_td.total_seconds() // 300)).sum() >= int(self.recovery_td.total_seconds() // 300)

        active_incidents = []  # list of dicts: {"ts": Timestamp, "xy": np.array}
        alarms = []
        last_global_alarm = pd.Timestamp("2000-01-01")

        for i, ts in enumerate(timestamps):
            # 1. Auto-resolve incidents if network recovered or TTL expired
            is_recovered = bool(sust_low.iloc[i])
            active_incidents = [
                inc for inc in active_incidents
                if not is_recovered and (ts - inc["ts"]) <= self.max_ttl_td
            ]

            if not bool(sust_high.iloc[i]):
                continue
            if (ts - last_global_alarm) < self.min_gap_td:
                continue

            xy = pred_xy_m[i]
            # 2. Check if this trigger belongs to an already-open incident in the same zone
            same_zone = any(
                float(np.linalg.norm(xy - inc["xy"])) <= self.zone_radius_m
                for inc in active_incidents
            )
            if not same_zone:
                alarms.append(ts)
                active_incidents.append({"ts": ts, "xy": xy.copy()})
                last_global_alarm = ts

        return alarms
