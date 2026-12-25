"""Filters.

Tilt (roll and pitch):
* accelerometer only: angle from the direction of gravity; no drift but noisy and
  fooled by the device's own acceleration;
* gyroscope only: integrate rates; smooth but drifts with the bias;
* complementary filter: high-pass the gyro, low-pass the accelerometer;
* Kalman filter per axis with state [angle, gyro bias], which also estimates the bias.

Position: constant-acceleration Kalman filter with the accelerometer as control
input and GPS as the measurement.
"""

from __future__ import annotations

import numpy as np


def accel_angles(accel: np.ndarray):
    ax, ay, az = accel[:, 0], accel[:, 1], accel[:, 2]
    roll = np.arctan2(ay, az)
    pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
    return roll, pitch


def gyro_integrate(rates: np.ndarray, dt: float, start: float = 0.0):
    return start + np.cumsum(rates) * dt


def complementary(rates: np.ndarray, acc_angle: np.ndarray, dt: float, alpha: float = 0.98):
    out = np.empty_like(acc_angle)
    angle = acc_angle[0]
    for i in range(len(acc_angle)):
        angle = alpha * (angle + rates[i] * dt) + (1 - alpha) * acc_angle[i]
        out[i] = angle
    return out


def kalman_tilt(rates, acc_angle, dt, q_angle=1e-6, q_bias=3e-7, r=3.0):
    """Two-state Kalman filter: x = [angle, bias]; predict with gyro, correct with accelerometer angle.

    Default noise values were tuned by grid search on a separate simulated run (seed 100),
    not on the runs used for the reported results (seeds 0 to 4).
    """
    x = np.array([acc_angle[0], 0.0])
    P = np.eye(2)
    F = np.array([[1, -dt], [0, 1]])
    B = np.array([dt, 0])
    Q = np.diag([q_angle, q_bias])
    H = np.array([[1.0, 0.0]])
    angles, biases = np.empty(len(rates)), np.empty(len(rates))
    for i, (w, z) in enumerate(zip(rates, acc_angle)):
        x = F @ x + B * w
        P = F @ P @ F.T + Q
        y = z - x[0]
        S = P[0, 0] + r
        K = P[:, 0] / S
        x = x + K * y
        P = (np.eye(2) - np.outer(K, H)) @ P
        angles[i], biases[i] = x
    return angles, biases


def dead_reckoning(accel, dt, v0, p0=0.0):
    vel = v0 + np.cumsum(accel) * dt
    return p0 + np.cumsum(vel) * dt


def kalman_position(accel, dt, gps_t, gps, t, sigma_a=0.3, sigma_gps=3.0, v0=0.0, p0=None):
    """State [position, velocity, accelerometer bias]; accelerometer drives the prediction."""
    x = np.array([gps[0] if p0 is None else p0, v0, 0.0])
    P = np.diag([sigma_gps**2, 4.0, 0.1])
    F = np.array([[1, dt, -0.5 * dt**2], [0, 1, -dt], [0, 0, 1]])
    B = np.array([0.5 * dt**2, dt, 0])
    Q = np.diag([0.25 * dt**4, dt**2, 0.0]) * sigma_a**2
    Q[2, 2] = 1e-8
    H = np.array([1.0, 0.0, 0.0])
    R = sigma_gps**2
    gps_idx = {int(round(tt / dt)): z for tt, z in zip(gps_t, gps)}
    out, std = np.empty(len(t)), np.empty(len(t))
    for i, a in enumerate(accel):
        x = F @ x + B * a
        P = F @ P @ F.T + Q
        if i in gps_idx:
            y = gps_idx[i] - H @ x
            S = H @ P @ H + R
            K = P @ H / S
            x = x + K * y
            P = P - np.outer(K, H @ P)
        out[i], std[i] = x[0], np.sqrt(P[0, 0])
    return out, std


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
