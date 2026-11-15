"""
Figures for the README.

Usage:  python make_figures.py       (run after run_experiments.py)
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from controllers.learned_acc import LearnedAcc
from monitor.rss_monitor import RssMonitor
from sim.drive import run_drive


def demo(learned):
    """One hard-braking drive without and with the monitor."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for col, (title, monitor) in enumerate([("Learned ACC only", None), ("Learned ACC + safety monitor", RssMonitor())]):
        result = run_drive("hard_brake", 3, learned, monitor, record=True)
        log = result["log"]
        t = log[:, 0]
        axes[0, col].plot(t, log[:, 2], label="ego speed", color="tab:blue")
        axes[0, col].plot(t, log[:, 3], label="lead speed", color="tab:gray", linestyle="--")
        axes[0, col].set_title(title + (" - COLLISION" if result["collision"] else " - no collision"), fontsize=10)
        axes[0, col].set_ylabel("speed [m/s]")
        axes[0, col].legend(fontsize=8)
        axes[1, col].plot(t, log[:, 1], color="tab:green", label="gap")
        axes[1, col].fill_between(t, 0, log[:, 1].max(), where=log[:, 5] > 0, color="tab:red", alpha=0.2,
                                  label="monitor is braking")
        axes[1, col].set_ylabel("gap [m]")
        axes[1, col].set_xlabel("time [s]")
        axes[1, col].set_xlim(8, t[-1] + 0.5)
        axes[1, col].legend(fontsize=8)
    fig.suptitle("Lead vehicle brakes hard at t = 10 s", fontsize=11)
    plt.tight_layout()
    plt.savefig("results/demo_hard_brake.png", dpi=130)
    plt.close()


def tradeoff():
    """Safety against unneeded takeovers, for the two things the monitor has to assume."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    rows = list(csv.DictReader(open("results/3_monitor_assumption.csv")))
    x = [float(r["assumed_lead_brake_mps2"]) for r in rows]
    axes[0].plot(x, [int(r["normal_drives_with_unneeded_takeover"]) for r in rows], "o-", color="tab:orange",
                 label="normal drives with unneeded takeover")
    axes[0].plot(x, [int(r["collisions_lead_brakes_10"]) for r in rows], "s-", color="tab:red",
                 label="collisions when the lead brakes with 10 m/s²")
    axes[0].set_xlabel("assumed strongest braking of the lead [m/s²]")
    axes[0].set_ylabel("drives out of 200")
    axes[0].set_title("Assumption about the lead vehicle", fontsize=10)
    axes[0].legend(fontsize=8)

    rows = {r["sensor_condition"]: r for r in csv.DictReader(open("results/4_sensor_conditions.csv"))}
    labels = ["0.3 s delay", "0.6 s delay", "0.6 s delay, added to response time", "1.0 s delay",
              "1.0 s delay, added to response time"]
    short = ["0.3 s", "0.6 s", "0.6 s\ncompensated", "1.0 s", "1.0 s\ncompensated"]
    pos = range(len(labels))
    axes[1].bar([p - 0.2 for p in pos], [int(rows[l]["hard_brake_collisions"]) for l in labels], 0.4,
                color="tab:red", label="collisions (lead brakes hard)")
    axes[1].bar([p + 0.2 for p in pos], [int(rows[l]["normal_drives_with_unneeded_takeover"]) for l in labels], 0.4,
                color="tab:orange", label="normal drives with unneeded takeover")
    axes[1].set_xticks(list(pos))
    axes[1].set_xticklabels(short, fontsize=8)
    axes[1].set_title("Sensor delay", fontsize=10)
    axes[1].set_ylim(0, 270)
    axes[1].set_ylabel("drives out of 200")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/tradeoff.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    demo(LearnedAcc())
    tradeoff()
    print("saved results/demo_hard_brake.png and results/tradeoff.png")
