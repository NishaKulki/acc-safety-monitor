"""
Records the inputs and outputs of the Python LeadTracker in real drives, so the
C++ port (cpp/) can be checked against it cycle by cycle.

Usage:  python tools/make_cpp_reference.py      -> cpp/data/reference.csv
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from controllers.learned_acc import LearnedAcc
from monitor import kalman_predictor as kp
from sim.drive import run_drive

CASES = [  # (scenario, seed, latency, noise_scale)
    ("hard_brake", 0, 0.6, 1.0), ("hard_brake", 1, 0.6, 1.0), ("hard_brake", 2, 1.0, 1.0),
    ("normal", 0, 0.0, 3.0), ("normal", 1, 0.6, 1.0),
    ("cut_in", 0, 0.3, 1.0), ("cut_out", 0, 0.6, 1.0), ("cut_out", 3, 0.0, 1.0),
]

if __name__ == "__main__":
    learned = LearnedAcc()
    rows = []
    original_update = kp.LeadTracker.update
    for case_id, (scenario, seed, latency, noise) in enumerate(CASES):
        def logged(self, ego_v, msg, _cid=case_id, _lat=latency):
            out = original_update(self, ego_v, msg)
            rows.append({"case": _cid, "latency": _lat, "ego_v": repr(float(ego_v)), "gap": repr(float(msg["gap"])),
                         "lead_v": "nan" if msg["lead_v"] is None else repr(float(msg["lead_v"])),
                         "valid": 0 if out is None else 1,
                         "out_gap": "nan" if out is None else repr(float(out[0])),
                         "out_lead_v": "nan" if out is None else repr(float(out[1]))})
            return out
        kp.LeadTracker.update = logged
        run_drive(scenario, seed, learned, kp.PredictiveRssMonitor(latency=latency),
                  latency=latency, noise_scale=noise)
    kp.LeadTracker.update = original_update
    path = os.path.join(os.path.dirname(__file__), "..", "cpp", "data", "reference.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote %d cycles from %d drives to %s" % (len(rows), len(CASES), os.path.normpath(path)))
