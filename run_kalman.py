"""
Experiment 7: Kalman filter + delay compensation in front of the monitor.
Same scenarios, same seeds (0-199) and same learned ACC as results 1 and 4.

Usage:  python run_kalman.py        (200 drives per cell)
        python run_kalman.py 20     (quick check)
Writes results/7_kalman_filter.csv
"""
import csv
import sys

from controllers.learned_acc import LearnedAcc
from monitor.kalman_predictor import PredictiveRssMonitor
from monitor.rss_monitor import RssMonitor
from sim.drive import run_drive
import config as cfg
from sim.world import Ego, Scenario, Sensor


def needed_takeovers(n, controller, noise_scale=1.0, latency=0.0):
    """Reference: normal drives in which the TRUE current gap broke the RSS limit
    (an RSS monitor with perfect, up-to-date knowledge would have taken over)."""
    hits = 0
    for seed in range(n):
        sc = Scenario("normal", seed); ego = Ego(sc.ego_v0); sensor = Sensor(seed, noise_scale, latency)
        mon = RssMonitor(); t = 0.0
        while t < cfg.MAX_TIME:
            sc.step(t, ego); gap = sc.gap(ego); msg = sensor.read(t, gap, sc.lead_v)
            accel = controller(ego.v, msg)
            override = mon.cycle(t, ego.v, {"gap": gap, "lead_v": sc.lead_v, "counter": msg["counter"]})
            ego.step(override if override is not None else accel); t += cfg.DT
            if sc.gap(ego) <= 0 or (ego.v == 0.0 and sc.lead_v == 0.0):
                break
        hits += mon.interventions > 0
    return hits


def batch(n, scenario, controller, make_monitor, **drive_args):
    return [run_drive(scenario, seed, controller, make_monitor(), **drive_args) for seed in range(n)]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    learned = LearnedAcc()
    cases = [("normal noise", {}), ("3x noise", {"noise_scale": 3.0}),
             ("0.3 s delay", {"latency": 0.3}), ("0.6 s delay", {"latency": 0.6}),
             ("1.0 s delay", {"latency": 1.0})]
    rows = []
    for label, drive_args in cases:
        lat = drive_args.get("latency", 0.0)
        reference = needed_takeovers(n, learned, drive_args.get("noise_scale", 1.0), lat)
        for mon_label, make in [("raw (original)", lambda: RssMonitor()),
                                ("Kalman + delay compensation", lambda: PredictiveRssMonitor(latency=lat))]:
            hard = batch(n, "hard_brake", learned, make, **drive_args)
            normal = batch(n, "normal", learned, make, **drive_args)
            cut_in = batch(n, "cut_in", learned, make, **drive_args)
            cut_out = batch(n, "cut_out", learned, make, **drive_args)
            row = {"sensor_condition": label, "monitor_input": mon_label,
                   "hard_brake_collisions": sum(r["collision"] for r in hard),
                   "cut_in_collisions": sum(r["collision"] for r in cut_in),
                   "cut_out_collisions": sum(r["collision"] for r in cut_out),
                   "normal_collisions": sum(r["collision"] for r in normal),
                   "normal_drives_with_unneeded_takeover": sum(r["interventions"] > 0 for r in normal),
                   "normal_drives_where_true_gap_broke_rss": reference,
                   "cut_in_drives_with_takeover": sum(r["interventions"] > 0 for r in cut_in),
                   "drives": n}
            rows.append(row)
            print(row, flush=True)
    with open("results/7_kalman_filter.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
