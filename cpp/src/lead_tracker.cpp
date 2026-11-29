#include "lead_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace acc {
namespace {

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r[i][j] += a[i][k] * b[k][j];
    return r;
}

Mat3 transpose(const Mat3& a) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i][j] = a[j][i];
    return r;
}

}  // namespace

LeadTracker::LeadTracker(double latency, const Params& p)
    : p_(p), n_delay_(static_cast<std::size_t>(std::lround(latency / p.dt))) {}

void LeadTracker::reset(double gap, double lead_v) {
    x_ = {gap, lead_v, 0.0};
    P_ = Mat3{};
    P_[0][0] = p_.noise_gap * p_.noise_gap;
    P_[1][1] = p_.noise_speed * p_.noise_speed;
    P_[2][2] = 4.0 * 4.0;
    has_state_ = true;
}

std::optional<Estimate> LeadTracker::update(double ego_v, const Measurement& m) {
    ego_hist_.push_back(ego_v);
    if (ego_hist_.size() > n_delay_ + 1) ego_hist_.pop_front();

    if (!m.lead_v) {
        has_state_ = false;
        return std::nullopt;
    }
    const double z0 = m.gap, z1 = *m.lead_v;
    const double ego_then = ego_hist_.front();  // ego speed when the message was measured
    const double dt = p_.dt;

    if (!has_state_) {
        reset(z0, z1);
    } else {
        // predict one step with the constant-acceleration model
        const Mat3 F = {{{1.0, dt, 0.5 * dt * dt}, {0.0, 1.0, dt}, {0.0, 0.0, 1.0}}};
        Vec3 xp{};
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) xp[i] += F[i][k] * x_[k];
        xp[0] -= ego_then * dt;               // the gap shrinks with ego speed
        xp[1] = std::max(0.0, xp[1]);
        x_ = xp;

        const Vec3 g = {dt * dt * dt / 6.0, dt * dt / 2.0, dt};
        Mat3 Q{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Q[i][j] = p_.jerk_std * p_.jerk_std * g[i] * g[j];
        P_ = mul(mul(F, P_), transpose(F));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) P_[i][j] += Q[i][j];

        if (std::abs(z0 - x_[0]) > p_.reset_gap_jump) {
            reset(z0, z1);                    // a different object appeared
        } else {
            // update with H = [[1,0,0],[0,1,0]]
            const double y0 = z0 - x_[0], y1 = z1 - x_[1];
            const double s00 = P_[0][0] + p_.noise_gap * p_.noise_gap;
            const double s01 = P_[0][1], s10 = P_[1][0];
            const double s11 = P_[1][1] + p_.noise_speed * p_.noise_speed;
            const double det = s00 * s11 - s01 * s10;
            const double i00 = s11 / det, i01 = -s01 / det, i10 = -s10 / det, i11 = s00 / det;
            double K[3][2];
            for (int i = 0; i < 3; ++i) {
                K[i][0] = P_[i][0] * i00 + P_[i][1] * i10;
                K[i][1] = P_[i][0] * i01 + P_[i][1] * i11;
            }
            for (int i = 0; i < 3; ++i) x_[i] += K[i][0] * y0 + K[i][1] * y1;
            Mat3 IKH{};
            for (int i = 0; i < 3; ++i) {
                IKH[i][i] = 1.0;
                IKH[i][0] -= K[i][0];
                IKH[i][1] -= K[i][1];
            }
            P_ = mul(IKH, P_);
        }
    }

    // roll the estimate forward over the delay
    double gap = x_[0], lead_v = x_[1], lead_a = x_[2];
    for (std::size_t i = 1; i < ego_hist_.size(); ++i) {
        gap += (lead_v - ego_hist_[i]) * dt;
        lead_v = std::max(0.0, lead_v + lead_a * dt);
        if (lead_v == 0.0) lead_a = 0.0;
    }
    gap -= p_.confidence_k * std::sqrt(P_[0][0]);
    lead_v -= p_.confidence_k * std::sqrt(P_[1][1]);
    return Estimate{std::max(0.0, gap), std::max(0.0, lead_v)};
}

}  // namespace acc
