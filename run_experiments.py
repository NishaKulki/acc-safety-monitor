"""
All experiments of the project.

Usage:  python run_experiments.py          (200 drives per cell, about 4 min)
        python run_experiments.py 20       (quick check)

Writes five tables to results/*.csv
"""
import csv
import sys

import numpy as np

import config as cfg
from controllers.learned_acc import LearnedAcc
from controllers.rule_acc import rule_acc
from monitor.rss_monitor import RssMonitor, rss_safe_gap
from sim.drive import run_drive
from sim.world import Ego, Scenario, Sensor, SCENARIOS

def batch(n, scenario, controller, monitor_args=None, **drive_args):
    """Run n drives. monitor_args=None means no monitor."""
    results = []
    for seed in range(n):
        monitor = RssMonitor(**monitor_args) if monitor_args is not None else None
        results.append(run_drive(scenario, seed, controller, monitor, **drive_args))
    return results


def count(results, key):
    return sum(bool(r[key]) for r in results)


def takeovers(results):
    """Number of drives in which Level 2 overrode the function at least once."""
    return sum(r["interventions"] > 0 for r in results)


def write_csv(name, rows):
    with open("results/%s.csv" % name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\n== %s ==" % name)
    for row in rows:
        print(row)


def table_function_vs_monitor(n, learned):
    rows = []
    for scenario in SCENARIOS:
        row = {"scenario": scenario, "drives": n}
        cases = [("rule_acc", rule_acc, None, {}), ("learned_acc", learned, None, {}),
                 ("learned_acc_with_monitor", learned, {}, {}), ("best_possible_braking", learned, None, {"best_possible": True})]
        for label, controller, monitor_args, extra in cases:
            results = batch(n, scenario, controller, monitor_args, **extra)
            row[label + "_collisions"] = count(results, "collision")
            if label == "learned_acc":
                hits = [r["impact_speed"] for r in results if r["collision"]]
                row["impact_speed_without_monitor"] = round(float(np.mean(hits)), 1) if hits else ""
            if label == "learned_acc_with_monitor":
                hits = [r["impact_speed"] for r in results if r["collision"]]
                row["impact_speed_with_monitor"] = round(float(np.mean(hits)), 1) if hits else ""
                row["drives_where_monitor_took_over"] = takeovers(results)
        rows.append(row)
    write_csv("1_function_vs_monitor", rows)


def table_network_vs_teacher(n, learned):
    """How far is the network from the rule it imitates, in situations it was / was not trained on?"""
    rows = []
    for scenario_name in SCENARIOS:
        diffs = []
        for seed in range(n):
            scenario = Scenario(scenario_name, seed)
            ego = Ego(scenario.ego_v0)
            sensor = Sensor(seed)
            t = 0.0
            while t < cfg.MAX_TIME and scenario.gap(ego) > 0 and not (ego.v == 0.0 and scenario.lead_v == 0.0):
                scenario.step(t, ego)
                msg = sensor.read(t, scenario.gap(ego), scenario.lead_v)
                accel = learned(ego.v, msg)
                diffs.append(abs(accel - rule_acc(ego.v, msg)))
                ego.step(accel)
                t += cfg.DT
        rows.append({"scenario": scenario_name, "seen_in_training": "yes" if scenario_name == "normal" else "no",
                     "mean_difference_mps2": round(float(np.mean(diffs)), 3),
                     "largest_difference_mps2": round(float(np.max(diffs)), 2)})
    write_csv("2_network_vs_teacher", rows)


def table_assumption(n, learned):
    rows = []
    for assumed in [2.0, 4.0, 6.0, 8.0, 9.0, 10.0]:
        args = {"lead_brake": assumed}
        rows.append({
            "assumed_lead_brake_mps2": assumed,
            "safe_gap_at_25mps_m": round(rss_safe_gap(25.0, 25.0, lead_brake=assumed), 1),
            "collisions_lead_brakes_4_to_8": count(batch(n, "hard_brake", learned, args), "collision"),
            "collisions_lead_brakes_10": count(batch(n, "hard_brake", learned, args, lead_brake=10.0), "collision"),
            "normal_drives_with_unneeded_takeover": takeovers(batch(n, "normal", learned, args)),
            "drives": n,
        })
    write_csv("3_monitor_assumption", rows)


def table_sensor(n, learned):
    cases = [
        ("perfect sensor",                         {"noise_scale": 0.0}, {}),
        ("normal noise",                           {}, {}),
        ("3x noise",                               {"noise_scale": 3.0}, {}),
        ("0.3 s delay",                            {"latency": 0.3}, {}),
        ("0.6 s delay",                            {"latency": 0.6}, {}),
        ("0.6 s delay, added to response time",    {"latency": 0.6}, {"response_time": cfg.RSS_RESPONSE_TIME + 0.6}),
        ("1.0 s delay",                            {"latency": 1.0}, {}),
        ("1.0 s delay, added to response time",    {"latency": 1.0}, {"response_time": cfg.RSS_RESPONSE_TIME + 1.0}),
        ("sensor frozen, Level 2 only",            {"freeze": True}, {"level3_enabled": False}),
        ("sensor frozen, Level 2 + 3",             {"freeze": True}, {}),
    ]
    rows = []
    for label, drive_args, monitor_args in cases:
        hard = batch(n, "hard_brake", learned, monitor_args, **drive_args)
        normal = batch(n, "normal", learned, monitor_args, **drive_args)
        rows.append({
            "sensor_condition": label,
            "hard_brake_collisions": count(hard, "collision"),
            "normal_collisions": count(normal, "collision"),
            "normal_drives_with_unneeded_takeover": takeovers(normal),
            "normal_drives_stopped_by_level3": count(normal, "sensor_fault"),
            "drives": n,
        })
    write_csv("4_sensor_conditions", rows)


def table_hysteresis(n, learned):
    """The first version of the monitor had no hysteresis. This table shows why it was added."""
    rows = []
    for release_gap in [0.0, cfg.MON_RELEASE_GAP]:
        args = {"release_gap": release_gap}
        hard = batch(n, "hard_brake", learned, args)
        delayed = batch(n, "hard_brake", learned, args, latency=0.6)
        rows.append({
            "release_gap_m": release_gap,
            "on_off_switches_per_hard_brake_drive": round(float(np.mean([r["interventions"] for r in hard])), 1),
            "hard_brake_collisions": count(hard, "collision"),
            "hard_brake_collisions_with_0.6s_delay": count(delayed, "collision"),
            "drives": n,
        })
    write_csv("5_hysteresis", rows)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    learned = LearnedAcc()
    table_function_vs_monitor(n, learned)
    table_network_vs_teacher(n, learned)
    table_assumption(n, learned)
    table_sensor(n, learned)
    table_hysteresis(n, learned)
