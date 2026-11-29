// C++ port of monitor/kalman_predictor.py (LeadTracker).
//
// Kalman filter + delay compensation for the lead object, used in front of
// the RSS monitor. State x = [gap, lead speed, lead acceleration]
// (constant-acceleration model). Each sensor message is a measurement taken
// `latency` seconds ago; the estimate is rolled forward over that delay with
// the ego speeds recorded since then, and the monitor gets a cautious estimate
// (mean minus CONFIDENCE_K standard deviations).
//
// Plain C++17, no external libraries, so it can run on an embedded target.
#pragma once

#include <array>
#include <deque>
#include <optional>

namespace acc {

struct Params {
    double dt = 0.05;             // monitor cycle [s]
    double noise_gap = 0.5;       // assumed measurement noise on the gap [m]
    double noise_speed = 0.3;     // assumed measurement noise on the lead speed [m/s]
    double jerk_std = 4.0;        // process noise [m/s^3]
    double reset_gap_jump = 8.0;  // a larger gap jump means a new object [m]
    double confidence_k = 3.0;    // cautious estimate: mean - k * sigma
};

struct Measurement {
    double gap;                   // measured gap [m]
    std::optional<double> lead_v; // measured lead speed [m/s]; empty = nothing in range
};

struct Estimate {
    double gap;                   // cautious gap now [m]
    double lead_v;                // cautious lead speed now [m/s]
};

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

class LeadTracker {
public:
    LeadTracker(double latency, const Params& p = Params{});

    // One monitor cycle. Returns the cautious current estimate,
    // or std::nullopt if nothing is in range.
    std::optional<Estimate> update(double ego_v, const Measurement& m);

    const Vec3& state() const { return x_; }
    const Mat3& covariance() const { return P_; }

private:
    void reset(double gap, double lead_v);

    Params p_;
    std::size_t n_delay_;
    std::deque<double> ego_hist_;  // ego speeds from (t - latency) to t
    bool has_state_ = false;
    Vec3 x_{};
    Mat3 P_{};
};

}  // namespace acc
