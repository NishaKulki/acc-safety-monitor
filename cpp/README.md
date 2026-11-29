# C++ port of the lead tracker

`monitor/kalman_predictor.py` (`LeadTracker`) rewritten in plain C++17, with no external libraries, so it could run on an embedded ECU.

It is the same algorithm: a constant-acceleration Kalman filter for the lead vehicle (state: gap, lead speed, lead acceleration), delay compensation over the known sensor latency, and a cautious estimate (mean minus 3 standard deviations) for the RSS monitor.

## Build and test

```
cd cpp
cmake -S . -B build
cmake --build build
cd build && ctest --output-on-failure
```

## How it is checked

`tools/make_cpp_reference.py` records the inputs and outputs of the Python tracker in 8 real drives (hard braking with 0.6 s and 1.0 s delay, normal traffic with 3x noise and with delay, a cut-in and two cut-outs) into `data/reference.csv`. The C++ test replays the same inputs and compares every output:

```
4105 cycles in 8 drives, largest difference to Python 7.46e-14, failures 0
```

## Files

```
include/lead_tracker.hpp        interface and parameters
src/lead_tracker.cpp            filter, delay compensation, cautious estimate
test/test_against_python.cpp    replays the recorded drives and compares with Python
data/reference.csv              recorded Python inputs and outputs
```
