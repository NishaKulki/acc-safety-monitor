"""
All tunable parameters in one place (like a calibration file).
Units: metres, seconds, m/s, m/s^2.
"""

# ---------------- Simulation ----------------
DT = 0.05                 # simulation step
MAX_TIME = 40.0           # length of one drive
CAR_LENGTH = 4.5

# ---------------- Ego vehicle ----------------
A_MAX = 2.0               # strongest acceleration
B_MAX = 8.0               # strongest braking the vehicle can physically do
ACTUATOR_LAG = 0.3        # time constant: the real acceleration follows the request slowly

# ---------------- Sensor (radar-like) ----------------
SENSOR_RANGE = 150.0
NOISE_GAP = 0.5           # normal noise on the measured gap [m]
NOISE_SPEED = 0.3         # normal noise on the measured lead speed [m/s]

# ---------------- Level 1: ACC function ----------------
SET_SPEED = 30.0          # driver's set speed
TIME_GAP = 1.6            # desired time gap to the lead vehicle
STANDSTILL_GAP = 5.0
ACC_MAX_BRAKE = 3.0       # an ACC is a comfort function, it may not brake harder than this
ACC_MAX_ACCEL = 1.5

# ---------------- Level 2: RSS safety monitor ----------------
RSS_RESPONSE_TIME = 0.5   # assumed time until the ego brakes (monitor cycle + actuator lag)
RSS_EGO_BRAKE = 6.0       # braking the ego is guaranteed to reach (less than B_MAX on purpose)
RSS_LEAD_BRAKE = 8.0      # ASSUMPTION: the lead vehicle never brakes harder than this
MON_BRAKE_COMMAND = 8.0   # what the monitor requests when the gap is not safe
MON_RELEASE_GAP = 3.0     # hysteresis: give control back only when the gap is this much above the safe gap

# ---------------- Level 3: monitor of the monitor's input ----------------
MON_SENSOR_TIMEOUT = 0.15 # sensor alive counter must change within this time
