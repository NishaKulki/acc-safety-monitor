"""
One-lane driving world: the ego vehicle, one lead object, and a sensor.

Scenarios (all parameters are drawn from the seed, so every run can be repeated):
  normal      : the lead speeds up and slows down gently (normal traffic)
  hard_brake  : the lead brakes hard to standstill
  cut_in      : a slower vehicle cuts in at a short gap
  cut_out     : the lead changes lane and reveals a standing vehicle
"""
from collections import deque

import numpy as np

import config as cfg

SCENARIOS = ["normal", "hard_brake", "cut_in", "cut_out"]
EVENT_TIME = 10.0          # the critical event happens after 10 s of normal following


class Ego:
    def __init__(self, v):
        self.x = 0.0
        self.v = v
        self.a = 0.0

    def step(self, accel_request):
        request = min(max(accel_request, -cfg.B_MAX), cfg.A_MAX)
        self.a += (request - self.a) * cfg.DT / cfg.ACTUATOR_LAG      # actuator lag
        self.x += self.v * cfg.DT
        self.v = max(0.0, self.v + self.a * cfg.DT)


class Scenario:
    """Moves the lead object. `gap` is the true free distance between ego and lead."""

    def __init__(self, name, seed, lead_brake=None):
        self.name = name
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.ego_v0 = float(rng.uniform(20.0, 30.0))
        self.lead_v = self.ego_v0
        self.lead_x = cfg.CAR_LENGTH + cfg.STANDSTILL_GAP + cfg.TIME_GAP * self.ego_v0   # steady following
        self.lead_a = 0.0
        self.event_done = False

        if name == "normal":
            self.lead_x += float(rng.uniform(0.0, 30.0))
            self.accel_plan = rng.uniform(-1.5, 1.5, size=int(cfg.MAX_TIME / 3.0) + 1)   # new value every 3 s
        elif name == "hard_brake":
            self.brake = float(rng.uniform(4.0, 8.0)) if lead_brake is None else lead_brake
        elif name == "cut_in":
            self.lead_x = 120.0                                    # far away lead first
            self.cut_gap = float(rng.uniform(8.0, 30.0))
            self.cut_dv = float(rng.uniform(0.0, 8.0))             # the vehicle that cuts in is this much slower
        elif name == "cut_out":
            self.reveal_gap = float(rng.uniform(40.0, 90.0))

    def step(self, t, ego):
        if self.name == "normal":
            self.lead_a = float(self.accel_plan[int(t / 3.0)])
            if self.lead_v <= 12.0:
                self.lead_a = max(self.lead_a, 0.0)
            if self.lead_v >= 32.0:
                self.lead_a = min(self.lead_a, 0.0)
        elif t >= EVENT_TIME and not self.event_done:
            self.event_done = True
            if self.name == "hard_brake":
                self.lead_a = -self.brake
            elif self.name == "cut_in":
                self.lead_x = ego.x + cfg.CAR_LENGTH + self.cut_gap
                self.lead_v = max(0.0, ego.v - self.cut_dv)
            elif self.name == "cut_out":
                self.lead_x = ego.x + cfg.CAR_LENGTH + self.reveal_gap
                self.lead_v = 0.0
        self.lead_x += self.lead_v * cfg.DT
        self.lead_v = max(0.0, self.lead_v + self.lead_a * cfg.DT)
        if self.lead_v == 0.0:
            self.lead_a = 0.0

    def gap(self, ego):
        return self.lead_x - ego.x - cfg.CAR_LENGTH


class Sensor:
    """
    Measures the gap and the speed of the lead object.
      noise_scale : 0 = perfect, 1 = normal noise, 3 = bad weather
      latency     : the message is this many seconds old
      freeze_at   : from this time on the sensor repeats its last message (alive counter stops)
    """

    def __init__(self, seed, noise_scale=1.0, latency=0.0, freeze_at=None):
        self.rng = np.random.default_rng(50000 + seed)
        self.noise_scale = noise_scale
        self.freeze_at = freeze_at
        self.counter = 0
        self.last = None
        self.buffer = deque(maxlen=int(round(latency / cfg.DT)) + 1)

    def read(self, t, gap, lead_v):
        if self.freeze_at is None or t < self.freeze_at or self.last is None:
            self.counter += 1
            if gap > cfg.SENSOR_RANGE:
                msg = {"gap": cfg.SENSOR_RANGE, "lead_v": None, "counter": self.counter}     # nothing in range
            else:
                msg = {"gap": max(0.0, gap + self.rng.normal(0, cfg.NOISE_GAP * self.noise_scale)),
                       "lead_v": max(0.0, lead_v + self.rng.normal(0, cfg.NOISE_SPEED * self.noise_scale)),
                       "counter": self.counter}
            if self.last is None:                                   # first reading: fill the delay line
                for _ in range(self.buffer.maxlen - 1):
                    self.buffer.append(dict(msg, counter=self.counter))
                    self.counter += 1
                msg["counter"] = self.counter
            self.last = msg
        self.buffer.append(self.last)
        return self.buffer[0]                                       # oldest message = delayed reading
