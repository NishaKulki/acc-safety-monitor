"""
Rule-based adaptive cruise control (the "teacher").

Keeps the set speed on a free road and a constant time gap behind a lead
vehicle. Like a real ACC it is a comfort function: it never brakes harder
than ACC_MAX_BRAKE. Emergencies are not its job.
"""
import config as cfg


def rule_acc(ego_v, msg):
    accel = 0.4 * (cfg.SET_SPEED - ego_v)                           # cruise
    if msg["lead_v"] is not None:
        wanted_gap = cfg.STANDSTILL_GAP + cfg.TIME_GAP * ego_v
        follow = 0.25 * (msg["gap"] - wanted_gap) + 0.6 * (msg["lead_v"] - ego_v)
        accel = min(accel, follow)
    return min(max(accel, -cfg.ACC_MAX_BRAKE), cfg.ACC_MAX_ACCEL)
