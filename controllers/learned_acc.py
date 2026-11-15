"""
Learned ACC: a small neural network that imitates the rule-based ACC.

Input : gap, ego speed, speed difference to the lead (scaled)
Output: requested acceleration

Training (behaviour cloning): the rule-based ACC drives 200 normal-traffic
scenarios (seeds 1000-1199). Small random disturbances are added to its
acceleration so that the data also contains states slightly off its usual
track. The network learns to give the teacher's answer for every state.

The network NEVER sees hard braking, cut-ins or standing vehicles in
training. The experiments use seeds 0-199.

Plain NumPy: 2 hidden layers of 32, tanh, Adam.
"""
import os

import numpy as np

import config as cfg
from controllers.rule_acc import rule_acc
from sim.world import Ego, Scenario, Sensor

WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), "weights.npz")
HIDDEN = 32


def features(ego_v, msg):
    lead_v = msg["lead_v"] if msg["lead_v"] is not None else ego_v
    return np.array([msg["gap"] / 100.0, ego_v / 30.0, (lead_v - ego_v) / 10.0])


def collect_data(n_drives=200):
    rng = np.random.default_rng(0)
    x, y = [], []
    for seed in range(1000, 1000 + n_drives):
        scenario = Scenario("normal", seed)
        ego = Ego(scenario.ego_v0)
        sensor = Sensor(seed, noise_scale=1.0)
        t = 0.0
        disturbance = 0.0
        while t < cfg.MAX_TIME:
            scenario.step(t, ego)
            msg = sensor.read(t, scenario.gap(ego), scenario.lead_v)
            teacher = rule_acc(ego.v, msg)
            x.append(features(ego.v, msg))
            y.append(teacher)
            if int(t / cfg.DT) % 40 == 0:
                disturbance = rng.normal(0, 0.8)                     # new disturbance every 2 s
            ego.step(teacher + disturbance)
            t += cfg.DT
            if scenario.gap(ego) <= 0:
                break
    return np.array(x), np.array(y) / cfg.ACC_MAX_BRAKE


def forward(net, x):
    h1 = np.tanh(x @ net["W1"] + net["b1"])
    h2 = np.tanh(h1 @ net["W2"] + net["b2"])
    return (h2 @ net["W3"] + net["b3"])[:, 0], h1, h2


def train(x, y, seed=0, epochs=30, batch=256, lr=0.003):
    rng = np.random.default_rng(seed)
    net = {"W1": rng.normal(0, 0.5, (3, HIDDEN)), "b1": np.zeros(HIDDEN),
           "W2": rng.normal(0, 0.3, (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
           "W3": rng.normal(0, 0.3, (HIDDEN, 1)), "b3": np.zeros(1)}
    m = {k: np.zeros_like(v) for k, v in net.items()}
    v = {k: np.zeros_like(val) for k, val in net.items()}
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            out, h1, h2 = forward(net, x[idx])
            d_out = (2.0 * (out - y[idx]) / len(idx))[:, None]
            grad = {"W3": h2.T @ d_out, "b3": d_out.sum(0)}
            d_h2 = (d_out @ net["W3"].T) * (1 - h2 ** 2)
            grad["W2"], grad["b2"] = h1.T @ d_h2, d_h2.sum(0)
            d_h1 = (d_h2 @ net["W2"].T) * (1 - h1 ** 2)
            grad["W1"], grad["b1"] = x[idx].T @ d_h1, d_h1.sum(0)
            step += 1
            for k in net:
                m[k] = 0.9 * m[k] + 0.1 * grad[k]
                v[k] = 0.999 * v[k] + 0.001 * grad[k] ** 2
                net[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return net


class LearnedAcc:
    def __init__(self, filename=WEIGHTS_FILE):
        data = np.load(filename)
        self.net = {k: data[k] for k in data.files}

    def __call__(self, ego_v, msg):
        out = forward(self.net, features(ego_v, msg)[None, :])[0][0] * cfg.ACC_MAX_BRAKE
        return float(min(max(out, -cfg.ACC_MAX_BRAKE), cfg.ACC_MAX_ACCEL))


if __name__ == "__main__":
    x, y = collect_data()
    keep = np.random.default_rng(1).permutation(len(x))
    train_idx, test_idx = keep[:60000], keep[60000:70000]
    net = train(x[train_idx], y[train_idx])
    error = np.abs(forward(net, x[test_idx])[0] - y[test_idx]).mean() * cfg.ACC_MAX_BRAKE
    print("samples: %d, mean difference to the teacher on held-out samples: %.3f m/s^2" % (len(train_idx), error))
    np.savez(WEIGHTS_FILE, **net)
    print("saved", WEIGHTS_FILE)
