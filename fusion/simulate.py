"""Simulated sensors with known ground truth.

Error models follow typical low-cost MEMS parts (order of magnitude only):
gyroscope white noise plus a slowly drifting bias, accelerometer noise plus
disturbances from the device's own motion, and GPS with metre-level noise at 1 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class ImuRun:
    t: np.ndarray
    roll: np.ndarray        # true angles, radians
    pitch: np.ndarray
    gyro: np.ndarray        # (n, 2) measured roll and pitch rates, rad/s
    accel: np.ndarray       # (n, 3) measured specific force, m/s^2
    dt: float


def imu(seconds=60.0, rate=100.0, gyro_noise=0.01, bias=(0.02, -0.015), bias_walk=0.0005,
        accel_noise=0.3, shake=1.5, seed=0) -> ImuRun:
    """A device tilting back and forth while being moved (accelerations that are not gravity)."""
    rng = np.random.default_rng(seed)
    dt = 1 / rate
    t = np.arange(0, seconds, dt)
    roll = 0.5 * np.sin(2 * np.pi * 0.10 * t) + 0.2 * np.sin(2 * np.pi * 0.37 * t)
    pitch = 0.4 * np.sin(2 * np.pi * 0.07 * t + 1.0) + 0.15 * np.sign(np.sin(2 * np.pi * 0.05 * t))
    pitch = np.convolve(pitch, np.ones(50) / 50, mode="same")  # smooth the step changes
    rates = np.gradient(np.column_stack([roll, pitch]), dt, axis=0)
    b = np.array(bias) + np.cumsum(rng.normal(0, bias_walk * np.sqrt(dt), (len(t), 2)), axis=0)
    gyro = rates + b + rng.normal(0, gyro_noise, (len(t), 2))
    # gravity in the body frame for roll (about x) then pitch (about y)
    gx = -G * np.sin(pitch)
    gy = G * np.sin(roll) * np.cos(pitch)
    gz = G * np.cos(roll) * np.cos(pitch)
    motion = shake * np.column_stack([np.sin(2 * np.pi * 1.3 * t), np.sin(2 * np.pi * 0.9 * t + 2), np.zeros_like(t)])
    motion *= (rng.random(len(t)) < 0.3)[:, None]  # bursts of movement
    accel = np.column_stack([gx, gy, gz]) + motion + rng.normal(0, accel_noise, (len(t), 3))
    return ImuRun(t, roll, pitch, gyro, accel, dt)


@dataclass
class GpsRun:
    t: np.ndarray
    pos: np.ndarray         # true position, m
    vel: np.ndarray
    accel: np.ndarray       # measured acceleration at IMU rate
    gps_t: np.ndarray
    gps: np.ndarray         # noisy positions at GPS rate
    dt: float


def gps_track(seconds=120.0, rate=100.0, gps_rate=1.0, gps_sigma=3.0, accel_sigma=0.2,
              accel_bias=0.05, outage=(60.0, 80.0), seed=0) -> GpsRun:
    """A vehicle on a straight road speeding up and slowing down; GPS drops out for 20 s."""
    rng = np.random.default_rng(seed)
    dt = 1 / rate
    t = np.arange(0, seconds, dt)
    a_true = 1.2 * np.sin(2 * np.pi * t / 40) + 0.4 * np.sin(2 * np.pi * t / 9)
    vel = np.cumsum(a_true) * dt + 5.0
    pos = np.cumsum(vel) * dt
    accel = a_true + accel_bias + rng.normal(0, accel_sigma, len(t))
    step = int(rate / gps_rate)
    idx = np.arange(0, len(t), step)
    if outage:
        idx = idx[(t[idx] < outage[0]) | (t[idx] >= outage[1])]
    gps = pos[idx] + rng.normal(0, gps_sigma, len(idx))
    return GpsRun(t, pos, vel, accel, t[idx], gps, dt)
