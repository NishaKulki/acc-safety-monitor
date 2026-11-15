"""Closed-loop simulation of one drive."""
import numpy as np

import config as cfg
from sim.world import Ego, EVENT_TIME, Scenario, Sensor


def run_drive(scenario_name, seed, controller, monitor=None, noise_scale=1.0, latency=0.0,
              freeze=False, lead_brake=None, record=False, best_possible=False):
    """
    controller : function (ego_v, sensor message) -> requested acceleration   (Level 1)
    monitor    : an RssMonitor or None                                         (Level 2 / 3)
    best_possible : ignore controller and monitor, brake fully from the moment of the event.
                    A collision in this mode could not have been avoided by any braking system.
    Returns a dict with the outcome and a few measurements.
    """
    scenario = Scenario(scenario_name, seed, lead_brake)
    ego = Ego(scenario.ego_v0)
    sensor = Sensor(seed, noise_scale, latency, freeze_at=EVENT_TIME - 1.0 if freeze else None)

    t = 0.0
    collided = False
    impact_speed = 0.0
    min_gap = float("inf")
    hardest_brake = 0.0
    speeds = []
    log = []

    while t < cfg.MAX_TIME:
        scenario.step(t, ego)
        gap = scenario.gap(ego)
        msg = sensor.read(t, gap, scenario.lead_v)

        accel = controller(ego.v, msg)                               # Level 1
        override = monitor.cycle(t, ego.v, msg) if monitor else None  # Level 2 / 3
        if override is not None:
            accel = override
        if best_possible and t >= EVENT_TIME:
            accel = -cfg.B_MAX

        ego.step(accel)
        t += cfg.DT
        gap = scenario.gap(ego)
        min_gap = min(min_gap, gap)
        hardest_brake = max(hardest_brake, -ego.a)
        speeds.append(ego.v)
        if record:
            log.append((t, gap, ego.v, scenario.lead_v, ego.a, 1 if override is not None else 0))

        if gap <= 0.0:
            collided = True
            impact_speed = ego.v - scenario.lead_v
            break
        if ego.v == 0.0 and scenario.lead_v == 0.0:
            break                                                    # both stand still

    return {
        "collision": collided,
        "impact_speed": impact_speed,
        "min_gap": min_gap,
        "hardest_brake": hardest_brake,
        "mean_speed": float(np.mean(speeds)),
        "interventions": monitor.interventions if monitor else 0,
        "override_time": monitor.active_cycles * cfg.DT if monitor else 0.0,
        "sensor_fault": monitor.sensor_fault if monitor else False,
        "log": np.array(log) if record else None,
    }

