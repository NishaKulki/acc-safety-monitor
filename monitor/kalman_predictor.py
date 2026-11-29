"""
Kalman filter + delay compensation in front of the RSS monitor.

Problem it addresses (README result 4): the monitor compared single, delayed,
raw measurements with the RSS limit. With a 0.6 s sensor delay it collided in
37 of 200 hard-brake drives.

What this module does, every monitor cycle:
  1. Filter   : a linear Kalman filter tracks the lead object with the state
                x = [gap, lead speed, lead acceleration]  (constant-acceleration model).
                Each sensor message is treated as a measurement of the past,
                taken `latency` seconds ago. The ego speed at that time is known
                from the monitor's own history.
  2. Predict  : the filtered state is rolled forward over the known delay,
                using the ego speeds recorded since then, to estimate the gap
                and lead speed NOW.
  3. Be cautious: the monitor uses the lower confidence bound (estimate minus
                CONFIDENCE_K standard deviations) for both gap and lead speed.
                Without this step, a smoothed estimate under heavy noise reacted
                too late in some hard-brake drives (found by testing).
  4. The RSS check of Level 2 then uses this estimate instead of the raw message.

Assumption: the monitor knows the sensor delay (in a real ECU, from a message
timestamp). Level 3 (alive counter) still uses the raw message, unchanged.
"""
from collections import deque

import numpy as np

import config as cfg

JERK_STD = 4.0             # process noise: how fast the lead's acceleration may change [m/s^3] (tuned on seeds 0-59)
RESET_GAP_JUMP = 8.0       # a gap jump larger than this [m] means a new object (cut-in / cut-out)
CONFIDENCE_K = 3.0         # the monitor uses the cautious estimate: mean minus 3 standard deviations


class LeadTracker:
    def __init__(self, latency=0.0):
        self.n_delay = int(round(latency / cfg.DT))
        self.ego_hist = deque(maxlen=self.n_delay + 1)    # ego speeds from (t - latency) to t
        self.x = None
        self.P = None
        self.R = np.diag([cfg.NOISE_GAP ** 2, cfg.NOISE_SPEED ** 2])
        self.H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def _F(self):
        dt = cfg.DT
        return np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])

    def _Q(self):
        dt = cfg.DT
        g = np.array([[dt ** 3 / 6.0], [dt ** 2 / 2.0], [dt]])
        return (JERK_STD ** 2) * (g @ g.T)

    def _reset(self, gap, lead_v):
        self.x = np.array([gap, lead_v, 0.0])
        self.P = np.diag([cfg.NOISE_GAP ** 2, cfg.NOISE_SPEED ** 2, 4.0 ** 2])

    def update(self, ego_v, msg):
        """Returns (gap_now, lead_v_now) or None if nothing is in range."""
        self.ego_hist.append(ego_v)
        if msg["lead_v"] is None:
            self.x = None
            return None
        z = np.array([msg["gap"], msg["lead_v"]])
        ego_then = self.ego_hist[0]                                  # ego speed when the message was measured

        if self.x is None:
            self._reset(*z)
        else:
            # predict one step: the gap changes with lead speed minus ego speed
            F = self._F()
            self.x = F @ self.x
            self.x[0] -= ego_then * cfg.DT
            self.x[1] = max(0.0, self.x[1])
            self.P = F @ self.P @ F.T + self._Q()
            if abs(z[0] - self.x[0]) > RESET_GAP_JUMP:              # a different object appeared
                self._reset(*z)
            else:
                y = z - self.H @ self.x
                S = self.H @ self.P @ self.H.T + self.R
                K = self.P @ self.H.T @ np.linalg.inv(S)
                self.x = self.x + K @ y
                self.P = (np.eye(3) - K @ self.H) @ self.P

        # roll the estimate forward over the delay, with the ego speeds recorded since then
        gap, lead_v, lead_a = self.x
        hist = list(self.ego_hist)
        for v_ego in hist[1:]:
            gap += (lead_v - v_ego) * cfg.DT
            lead_v = max(0.0, lead_v + lead_a * cfg.DT)
            if lead_v == 0.0:
                lead_a = 0.0
        gap -= CONFIDENCE_K * np.sqrt(self.P[0, 0])
        lead_v -= CONFIDENCE_K * np.sqrt(self.P[1, 1])
        return max(0.0, gap), max(0.0, lead_v)


class PredictiveRssMonitor:
    """The unchanged RSS monitor, fed with the Kalman estimate instead of the raw message."""

    def __init__(self, latency=0.0, **monitor_args):
        from monitor.rss_monitor import RssMonitor
        self.inner = RssMonitor(**monitor_args)
        self.tracker = LeadTracker(latency)

    def cycle(self, t, ego_v, msg):
        est = self.tracker.update(ego_v, msg)
        filtered = dict(msg)
        if est is None:
            filtered["lead_v"] = None
        else:
            filtered["gap"], filtered["lead_v"] = est
        return self.inner.cycle(t, ego_v, filtered)

    # expose the counters that run_drive() reads
    @property
    def interventions(self):
        return self.inner.interventions

    @property
    def active_cycles(self):
        return self.inner.active_cycles

    @property
    def sensor_fault(self):
        return self.inner.sensor_fault
