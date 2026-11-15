"""
Small checks for the simulation, the controllers and the monitor.
Run with:  python -m pytest tests      or      python tests/test_all.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config as cfg
from controllers.learned_acc import LearnedAcc
from controllers.rule_acc import rule_acc
from monitor.rss_monitor import RssMonitor, rss_safe_gap
from sim.drive import run_drive
from sim.world import Ego


def test_ego_never_drives_backwards():
    ego = Ego(2.0)
    for _ in range(100):
        ego.step(-cfg.B_MAX)
    assert ego.v == 0.0


def test_rule_acc_respects_its_comfort_limits():
    assert rule_acc(30.0, {"gap": 1.0, "lead_v": 0.0, "counter": 1}) == -cfg.ACC_MAX_BRAKE
    assert rule_acc(0.0, {"gap": cfg.SENSOR_RANGE, "lead_v": None, "counter": 1}) == cfg.ACC_MAX_ACCEL


def test_safe_gap_grows_with_ego_speed_and_with_a_slower_lead():
    assert rss_safe_gap(30.0, 25.0) > rss_safe_gap(20.0, 25.0)
    assert rss_safe_gap(25.0, 10.0) > rss_safe_gap(25.0, 25.0)


def test_safe_gap_grows_when_the_lead_may_brake_harder():
    assert rss_safe_gap(25.0, 25.0, lead_brake=10.0) > rss_safe_gap(25.0, 25.0, lead_brake=6.0)


def test_monitor_is_silent_at_a_large_gap_and_brakes_at_a_small_one():
    monitor = RssMonitor()
    assert monitor.cycle(0.0, 25.0, {"gap": 100.0, "lead_v": 25.0, "counter": 1}) is None
    assert monitor.cycle(0.05, 25.0, {"gap": 5.0, "lead_v": 25.0, "counter": 2}) == -cfg.MON_BRAKE_COMMAND


def test_monitor_hysteresis_keeps_braking_just_above_the_limit():
    monitor = RssMonitor()
    limit = rss_safe_gap(25.0, 25.0)
    monitor.cycle(0.0, 25.0, {"gap": limit - 1.0, "lead_v": 25.0, "counter": 1})
    assert monitor.cycle(0.05, 25.0, {"gap": limit + 1.0, "lead_v": 25.0, "counter": 2}) is not None
    assert monitor.cycle(0.10, 25.0, {"gap": limit + cfg.MON_RELEASE_GAP + 1.0, "lead_v": 25.0, "counter": 3}) is None


def test_level3_detects_a_frozen_sensor():
    monitor = RssMonitor()
    for cycle in range(10):
        monitor.cycle(cycle * cfg.DT, 25.0, {"gap": 100.0, "lead_v": 25.0, "counter": 7})
    assert monitor.sensor_fault


def test_network_is_close_to_the_rule_in_normal_following():
    learned = LearnedAcc()
    msg = {"gap": 45.0, "lead_v": 24.0, "counter": 1}
    assert abs(learned(25.0, msg) - rule_acc(25.0, msg)) < 0.3


def test_normal_drive_has_no_collision_and_no_takeover():
    result = run_drive("normal", 0, LearnedAcc(), RssMonitor())
    assert not result["collision"] and result["interventions"] == 0


def test_hard_brake_collides_without_monitor_and_not_with_it():
    learned = LearnedAcc()
    assert run_drive("hard_brake", 0, learned)["collision"]
    assert not run_drive("hard_brake", 0, learned, RssMonitor())["collision"]


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print("%d tests passed" % len(tests))
