# IMU Sensor Fusion

Sensor fusion for low-cost IoT devices, from algorithm to microcontroller code:

1. **Tilt estimation** (roll and pitch) from a gyroscope and an accelerometer: complementary filter and a two-state Kalman filter that also learns the gyro bias.
2. **Positioning** from 1 Hz GPS and a 100 Hz accelerometer with a Kalman filter that keeps working through a 20-second GPS outage.
3. The complementary filter in **C**, in floating point and in **Q16.16 fixed point** for microcontrollers without a floating-point unit, verified against the Python version.

## Why fusion

Each sensor alone fails in a different way. The accelerometer measures gravity (so it knows "down") but also every bump and turn. The gyroscope is smooth but its small bias integrates into unbounded drift. GPS has no drift but is noisy, slow and drops out. Fusion keeps each sensor's strength and cancels its weakness.

## Simulation

Ground truth is known because the sensors are simulated (`fusion/simulate.py`), with error levels typical of cheap MEMS parts: gyro noise 0.01 rad/s plus a bias of about 1° per second that drifts slowly, accelerometer noise 0.3 m/s² plus bursts of the device's own movement, GPS noise 3 m at 1 Hz with an outage from 60 to 80 s. Results are averaged over 5 independent runs (seeds 0 to 4). The Kalman noise settings and the complementary filter's α were chosen on a separate run (seed 100).

## Results

`python -m fusion.experiments` (about 3 seconds)

**Roll angle error (RMSE, degrees)**

| Method | RMSE |
|---|---|
| Accelerometer only | 3.81 |
| Gyroscope only | 44.21 (drift) |
| Complementary filter, α = 0.98 | 0.95 |
| **Kalman filter with bias state** | **0.44** |

Complementary filter α sweep: 0.90 → 1.80°, 0.95 → 1.38°, **0.98 → 0.95°**, 0.99 → 1.30°, 0.995 → 2.44°. Too little gyro weight lets accelerometer noise through; too much lets the bias drift in.

The Kalman filter's bias estimate was within 0.08°/s of the true average bias.

**Position error (RMSE, metres)**

| Method | Whole run | During the 20 s GPS outage |
|---|---|---|
| GPS, interpolated between fixes | 15.2 | (holding the last fix: 199.6) |
| Accelerometer dead reckoning | 162.1 | |
| **Kalman filter (GPS + accelerometer)** | **1.6** | **1.6** |

The filter's ±3σ band contained the true position 100% of the time, so its uncertainty estimate is honest, if a little cautious. During the outage the filter predicts from the accelerometer and its uncertainty grows until GPS returns.

![position](results/position.png)

**C implementation**

| Check | Result |
|---|---|
| C float vs Python | max difference 0.00003° |
| C Q16.16 fixed point vs Python | max difference 0.08° |
| Fixed-point filter vs truth | RMSE 0.90° (same accuracy as floating point) |

`c/complementary.c` has no dependencies beyond `<stdint.h>` and uses 64-bit intermediates for the fixed-point multiply, so it drops into an Arduino or STM32 project.

![tilt](results/tilt.png)

## Run it

```bash
pip install -r requirements.txt pytest
python -m fusion.experiments
pytest -q        # 8 tests; the C tests compile c/complementary.c with the system compiler
```

## Tests

Static tilt from gravity, exact gyro integration, fusion beating both single sensors, the Kalman filter recovering a known constant bias, the position filter beating dead reckoning with uncertainty that grows during the outage, and the C float and fixed-point versions matching Python.

## Limitations

* Simulated sensors only; real IMUs add temperature-dependent bias, scale errors and axis misalignment that need calibration.
* Roll and pitch only. Yaw needs a magnetometer or GPS heading, and large angles call for a quaternion filter (for example Madgwick or Mahony).
* One-dimensional position along a road; a full navigation filter would be 2-D or 3-D with orientation in the state.

## License

MIT
