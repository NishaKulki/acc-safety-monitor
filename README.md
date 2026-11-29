# Runtime safety monitor for a learned adaptive cruise control (ACC)

## The question

Driving functions are moving from hand-written rules to neural networks. A network cannot be reviewed line by line like normal code. So:

> **If the ACC function is a neural network, can a simple, independent monitor keep it safe? And what does that monitor need to know that it cannot know?**

This project answers the question in a small simulation, with numbers.

- **Level 1 – the function:** a neural network that drives the ACC. It learned by imitating a rule-based ACC in normal traffic.
- **Level 2 – the monitor:** an independent check based on the RSS safe-distance rule. It brakes when the gap is no longer safe.
- **Level 3 – the monitor's input:** an alive check on the sensor.

The three levels follow the monitoring concept used in engine control units (EGAS). The safe-distance rule is RSS (Responsibility-Sensitive Safety; Shalev-Shwartz, Shammah and Shashua, 2017).

Everything is plain Python with NumPy and Matplotlib, including the neural network. The Kalman filter of result 7 is also ported to C++ (`cpp/`) and checked against the Python version.

![demo](results/demo_hard_brake.png)

## Short answer

1. **Yes, in the tested situations.** With the monitor, the learned ACC had no avoidable collision in 800 drives. Without it, it collided in 403.
2. **But the monitor depends on four things it cannot know for sure:** how hard another driver may brake, how old its sensor data is, how noisy its sensor data is, and what another driver is about to do. Each one is measured below.

## How to run

```
pip install -r requirements.txt

python tests/test_all.py              # 10 small tests, a few seconds
python -m controllers.learned_acc     # train the network, about 5 s (weights are already included)
python run_experiments.py             # all experiments, 200 drives per case, about 2 min
python run_kalman.py                  # experiment 7, about 3 min
python make_figures.py                # figures for this page

cd cpp && cmake -S . -B build && cmake --build build && cd build && ctest   # C++ port of the filter
```

`python run_experiments.py 20` runs a quick version. All results are written to `results/`. All parameters are in `config.py`.

## Project structure

```
config.py                    all parameters (vehicle, sensor, ACC, monitor)
sim/world.py                 ego vehicle, lead vehicle scenarios, sensor (noise, delay, freeze)
sim/drive.py                 closed-loop simulation of one drive
controllers/rule_acc.py      rule-based ACC (the teacher)
controllers/learned_acc.py   neural network ACC: data collection, training, use
monitor/rss_monitor.py       the safety monitor (Level 2 and Level 3)
run_experiments.py           experiments 1-5
run_kalman.py                experiment 7 (Kalman filter)
monitor/kalman_predictor.py  Kalman filter + delay compensation in front of the monitor
cpp/                         C++17 port of the Kalman filter, with a test against the Python version
tools/make_cpp_reference.py  records Python filter inputs/outputs for the C++ test
make_figures.py              figures
tests/test_all.py            tests
```

## Setup

**Vehicle.** One lane. The ego vehicle can brake with up to 8 m/s². The real acceleration follows the request with a lag of 0.3 s.

**Scenarios.** Every drive starts at 20 to 30 m/s. The event happens after 10 s.

| Scenario | What happens |
|---|---|
| normal | The lead speeds up and slows down gently (at most 1.5 m/s²). |
| hard brake | The lead brakes to standstill with 4 to 8 m/s². |
| cut-in | A vehicle up to 8 m/s slower cuts in 8 to 30 m ahead. |
| cut-out | The lead changes lane and reveals a standing vehicle 40 to 90 m ahead. |

**Level 1.** The rule-based ACC keeps a time gap of 1.6 s. Like a real ACC it is a comfort function and never brakes harder than 3 m/s². The network (3 inputs, 2 hidden layers of 32) was trained on 60 000 samples from 200 normal-traffic drives. It never saw a hard brake, a cut-in or a standing vehicle. Training uses seeds 1000–1199, all experiments use seeds 0–199.

**Level 2.** The monitor computes the RSS safe gap from the ego speed and the measured lead speed. It assumes a response time of 0.5 s, ego braking of 6 m/s² and that the lead never brakes harder than 8 m/s². If the measured gap is shorter, it requests full braking. It gives control back when the gap is 3 m above the limit.

**Level 3.** If the sensor's alive counter does not change for 0.15 s, the monitor requests a latched safe stop.

**Sensor.** Measures the gap and the lead speed. Normal noise is 0.5 m and 0.3 m/s. Function and monitor use the same sensor.

## Results

200 drives per number.

### 1. Does the monitor make the learned ACC safe?

Collisions out of 200:

| Scenario | Rule ACC | Learned ACC | Learned ACC + monitor | Best possible braking |
|---|---|---|---|---|
| normal | 0 | 0 | 0 | 0 |
| hard brake | 200 | 200 | **0** | 0 |
| cut-in | 3 | 3 | **0** | 0 |
| cut-out | 195 | 200 | **28** | 28 |

"Best possible braking" brakes fully from the moment of the event. A collision in that column could not be avoided by any braking system.

- The monitor removed every avoidable collision. The 28 that remain in the cut-out scenario are the same 28 that full braking cannot avoid. The monitor still lowered their mean impact speed from 16.4 to 11.9 m/s.
- The monitor took over in 4 of 200 normal drives where nothing was wrong.

### 2. Was the network the problem?

Difference between the network and the rule it imitates, in m/s²:

| Scenario | Seen in training | Mean difference | Largest difference |
|---|---|---|---|
| normal | yes | 0.04 | 0.33 |
| hard brake | no | 0.03 | 0.94 |
| cut-in | no | 0.05 | 0.55 |
| cut-out | no | 0.05 | 1.77 |

No. The network copied its teacher well, also in situations it never saw. It collided because it copied the teacher's limit of 3 m/s² braking. Two things follow. A learned function inherits the limits of what it learned from. And the mean looks fine everywhere, while the largest error is five times bigger outside the training data. A mean says nothing about the worst case.

### 3. The monitor has to assume how hard the lead can brake

| Assumed strongest lead braking | Safe gap at 25 m/s | Collisions, lead brakes 4–8 m/s² | Collisions, lead brakes 10 m/s² | Normal drives with unneeded takeover |
|---|---|---|---|---|
| 2 m/s² | 0.0 m | 0 | 8 | 0 |
| 4 m/s² | 0.0 m | 0 | 0 | 0 |
| 6 m/s² | 17.0 m | 0 | 0 | 0 |
| 8 m/s² | 30.0 m | 0 | 0 | 4 |
| 9 m/s² | 34.4 m | 0 | 0 | 60 |
| 10 m/s² | 37.8 m | 0 | 0 | 141 |

- A cautious assumption is expensive. Going from 8 to 10 m/s² raises unneeded takeovers from 4 to 141 of 200 normal drives.
- Testing cannot tell me which value is right. Assuming 4, 6 or 8 m/s² gives the same result in 400 drives: no collision. Only the mathematical guarantee is different. A wrong assumption shows up only at 2 m/s².

![tradeoff](results/tradeoff.png)

### 4. The monitor trusts its sensor

| Sensor condition | Collisions (hard brake) | Collisions (normal) | Normal drives with unneeded takeover | Normal drives stopped by Level 3 |
|---|---|---|---|---|
| perfect sensor | 0 | 0 | 1 | 0 |
| normal noise | 0 | 0 | 4 | 0 |
| 3x noise | 0 | 0 | 84 | 0 |
| 0.3 s delay | 0 | 0 | 6 | 0 |
| 0.6 s delay | 37 | 0 | 7 | 0 |
| 0.6 s delay, added to response time | 0 | 0 | 194 | 0 |
| 1.0 s delay | 200 | 0 | 9 | 0 |
| 1.0 s delay, added to response time | 0 | 0 | 200 | 0 |
| sensor frozen, Level 2 only | 200 | 77 | 0 | 0 |
| sensor frozen, Level 2 + 3 | 0 | 0 | 0 | 200 |

- **Delay.** Up to 0.3 s the margins are enough. At 0.6 s the monitor reacts in every drive and still collides in 37. At 1.0 s it collides in all 200. Adding the delay to the response time removes the collisions, and then the monitor takes over in 194 to 200 of 200 normal drives. At that point the ACC is no longer usable.
- **Noise.** Three times the noise causes no collision, but 84 of 200 normal drives get an unneeded takeover. The monitor compares single raw measurements with a limit. It does not filter.
- **Frozen sensor.** Level 2 alone cannot see it: 200 collisions, and 77 even in normal traffic. Level 3 catches all of them. The price is that every drive ends in a stop.

### 5. A design mistake found by testing

The first version of the monitor gave control back as soon as the gap was safe again.

| Release hysteresis | On/off switches per hard-brake drive | Collisions | Collisions with 0.6 s delay |
|---|---|---|---|
| 0 m | 19.6 | 0 | 200 |
| 3 m | 3.2 | 0 | 37 |

Without hysteresis the monitor switched on and off about 20 times per drive. Each release let the ACC accelerate again. With normal sensor data that was only uncomfortable. With delayed data it caused a collision in every drive.

### 6. Cut-ins: the monitor cannot tell harmless from dangerous

In the cut-in scenario the ACC alone collided in only 3 of 200 drives. The monitor took over in all 200. It sees a vehicle inside the safe gap and brakes fully, because it cannot know whether that vehicle will pull away or brake.

### 7. A Kalman filter with delay compensation in front of the monitor

Result 4 showed that the monitor compared single, delayed, raw measurements with the RSS limit. This experiment puts a state estimator between the sensor and the unchanged monitor (`monitor/kalman_predictor.py`):

1. A linear Kalman filter tracks the lead object with the state gap, lead speed and lead acceleration (constant-acceleration model). Each message is treated as a measurement taken `latency` seconds ago; the ego speed at that time comes from the monitor's own history.
2. The estimate is rolled forward over the known delay to the present.
3. The monitor uses a cautious estimate: the mean minus 3 standard deviations for both gap and lead speed.

The monitor is assumed to know the delay (in a real ECU, from a message timestamp). Level 3 still uses the raw alive counter. "True gap broke RSS" counts the normal drives in which the real, current gap was below the RSS limit, so a monitor with perfect knowledge would also have taken over.

200 drives per number (`python run_kalman.py`, results in `results/7_kalman_filter.csv`):

| Sensor condition | Monitor input | Hard-brake collisions | Cut-out collisions | Normal drives with takeover | Normal drives where true gap broke RSS |
|---|---|---|---|---|---|
| normal noise | raw | 0 | 28 | 4 | 1 |
| normal noise | Kalman | 0 | 28 | 4 | 1 |
| 3x noise | raw | 0 | 28 | 84 | 0 |
| 3x noise | Kalman | 2 | 32 | 18 | 0 |
| 0.3 s delay | raw | 0 | 57 | 6 | 15 |
| 0.3 s delay | Kalman | 0 | 57 | 44 | 15 |
| 0.6 s delay | raw | 37 | 110 | 7 | 46 |
| 0.6 s delay | Kalman | **0** | 85 | 89 | 46 |
| 1.0 s delay | raw | 200 | 200 | 9 | 85 |
| 1.0 s delay | Kalman | **0** | 136 | 168 | 85 |

- **Delay.** With the filter, the hard-brake collisions caused by delay disappear: 37 to 0 at 0.6 s, and 200 to 0 at 1.0 s. Cut-out collisions also fall (110 to 85, 200 to 136), but stay far above the 28 that no braking can avoid.
- **The raw monitor was missing real violations.** With delay, the ACC itself reacts late and the true gap breaks the RSS limit in 46 (0.6 s) and 85 (1.0 s) of 200 normal drives. The raw monitor reacted in only 7 and 9. The filtered monitor reacts in 89 and 168: it catches the real violations, plus extra takeovers caused by its cautious margin.
- **Noise.** Under 3x noise the filter cuts unneeded takeovers from 84 to 18, but it allowed 2 hard-brake collisions and 4 extra cut-out collisions that the raw monitor did not have. A first version without the cautious margin had 10; the margin reduced but did not remove the problem. The filter assumes the normal sensor noise, so it is overconfident when the real noise is three times larger.
- **Cut-ins.** Nothing changes: the monitor still takes over in all 200 cut-in drives, because a better estimate of where the vehicle is says nothing about what it will do next.

Limits of this experiment: the two filter settings (process noise and the 3-sigma margin) were tuned on seeds 0-59, which are part of the test seeds 0-199; the delay is assumed known; the filter's noise model is fixed.

## Limitations

- **One lane, braking only.** 28 collisions could only be avoided by steering, which this project does not have.
- **Function and monitor share one sensor.** A wrong measurement fools both at the same time. Level 3 only catches a sensor that stops sending.
- **The ego braking is assumed to be known.** On a wet road 6 m/s² may not be available. The monitor would not know.
- **Other vehicles follow a script.** Real drivers react to the ego vehicle.
- **The network is small and gets three clean numbers.** A real learned ACC starts from camera or radar data. Most failures of learned systems come from that perception step, which is missing here.
- **200 drives per case** cannot show rare events. Result 3 shows this directly.
- **Takeovers are only counted.** There is no model of passenger comfort or of traffic behind the ego vehicle.

## Open questions

Each result points to a question that a rule-based monitor cannot answer.

| What the project showed | Open question | Field |
|---|---|---|
| The right assumption about other drivers cannot be found by testing (result 3). | How do you choose and justify assumptions about other road users, and prove safety instead of sampling it? | Formal verification, safety validation (ISO 21448 / SOTIF, IEEE 2846) |
| Covering delay or noise with margin makes the function unusable (result 4). | How should a monitor reason with uncertain and late measurements instead of single raw values? | State estimation, sensor fusion |
| The monitor brakes for every cut-in (result 6). | How can a monitor use a prediction of what other vehicles will do, and stay safe when the prediction is wrong? | Prediction, decision making under uncertainty |
| The network looked fine on average and had its largest error outside the training data (result 2). | How do you find and bound the worst case of a learned function? | Verification of neural networks, machine learning |
| Function and monitor fail together when the shared sensor is wrong. | How do you build a monitor that is independent of a learned perception system? | Safety architecture for autonomous systems |
| 28 collisions needed steering. | When is braking not the safe reaction, and how do you plan a safe manoeuvre in real time? | Motion planning |

## Possible next steps

- A filter that estimates the sensor noise online instead of assuming it (result 7).
- A second, independent sensor for the monitor.
- A learned perception step in front of the network.
- A second lane and an evasive manoeuvre.
