"""
Runtime safety monitor for the ACC function.

Same 3-level structure as the EGAS monitoring concept in engine control:

  Level 1 : the ACC function (rule-based or learned). Not part of this file.
  Level 2 : function monitoring with the RSS safe-distance rule
            (Responsibility-Sensitive Safety, Shalev-Shwartz et al., 2017).
            The gap is safe if the ego can still stop behind the lead even when
              - the lead brakes as hard as RSS_LEAD_BRAKE, and
              - the ego first accelerates for RSS_RESPONSE_TIME and then brakes
                with only RSS_EGO_BRAKE.
            If the measured gap is shorter, the monitor overrides the function
            and brakes. It gives control back when the gap is safe again,
            plus a hysteresis (MON_RELEASE_GAP) so it does not switch on and
            off around the limit.
  Level 3 : monitoring of the monitor's own input: alive counter of the sensor.
            A stale sensor leads to a latched safe stop.

The monitor does not import anything from the controllers.
"""
import config as cfg


def rss_safe_gap(ego_v, lead_v, response_time=None, ego_brake=None, lead_brake=None):
    rho = cfg.RSS_RESPONSE_TIME if response_time is None else response_time
    b_ego = cfg.RSS_EGO_BRAKE if ego_brake is None else ego_brake
    b_lead = cfg.RSS_LEAD_BRAKE if lead_brake is None else lead_brake
    v_after = ego_v + rho * cfg.A_MAX                                # worst case: still accelerating
    gap = ego_v * rho + 0.5 * cfg.A_MAX * rho ** 2 + v_after ** 2 / (2 * b_ego) - lead_v ** 2 / (2 * b_lead)
    return max(0.0, gap)


class RssMonitor:
    def __init__(self, response_time=None, lead_brake=None, level3_enabled=True, release_gap=None):
        self.response_time = response_time
        self.lead_brake = lead_brake
        self.level3_enabled = level3_enabled
        self.release_gap = cfg.MON_RELEASE_GAP if release_gap is None else release_gap

        self.active = False                       # Level 2 is overriding right now
        self.interventions = 0                    # how many times Level 2 took over
        self.active_cycles = 0
        self.sensor_fault = False                 # Level 3, latched
        self.first_trigger_time = None
        self._last_counter = None
        self._stale_cycles = 0

    def cycle(self, t, ego_v, msg):
        """Returns None if the function may drive, otherwise the acceleration the monitor demands."""
        if self.level3_enabled and not self.sensor_fault:
            self._stale_cycles = self._stale_cycles + 1 if msg["counter"] == self._last_counter else 0
            self._last_counter = msg["counter"]
            if self._stale_cycles * cfg.DT > cfg.MON_SENSOR_TIMEOUT:
                self.sensor_fault = True
                self.first_trigger_time = self.first_trigger_time or t
        if self.sensor_fault:
            return -cfg.MON_BRAKE_COMMAND

        unsafe = False
        if msg["lead_v"] is not None:
            needed = rss_safe_gap(ego_v, msg["lead_v"], self.response_time, None, self.lead_brake)
            if self.active:
                needed += self.release_gap           # hysteresis while the monitor is braking
            unsafe = msg["gap"] < needed
        if unsafe and not self.active:
            self.interventions += 1
            self.first_trigger_time = self.first_trigger_time or t
        self.active = unsafe
        if unsafe:
            self.active_cycles += 1
            return -cfg.MON_BRAKE_COMMAND
        return None
