import numpy as np
import pytest

from fusion import cbind
from fusion.filters import (accel_angles, complementary, dead_reckoning, gyro_integrate, kalman_position,
                            kalman_tilt, rmse)
from fusion.simulate import G, gps_track, imu


def test_accel_angles_static():
    roll, pitch = np.deg2rad(20), np.deg2rad(-10)
    a = np.array([[-G * np.sin(pitch), G * np.sin(roll) * np.cos(pitch), G * np.cos(roll) * np.cos(pitch)]])
    r, p = accel_angles(a)
    assert r[0] == pytest.approx(roll) and p[0] == pytest.approx(pitch)


def test_gyro_integration_is_exact_without_noise():
    assert gyro_integrate(np.full(100, 0.5), 0.01)[-1] == pytest.approx(0.5)


def test_fusion_beats_single_sensors():
    d = imu(seconds=30, seed=3)
    acc, _ = accel_angles(d.accel)
    w = d.gyro[:, 0]
    e_acc = rmse(acc, d.roll)
    e_gyro = rmse(gyro_integrate(w, d.dt, acc[0]), d.roll)
    e_comp = rmse(complementary(w, acc, d.dt), d.roll)
    e_kf = rmse(kalman_tilt(w, acc, d.dt)[0], d.roll)
    assert e_comp < e_acc and e_comp < e_gyro
    assert e_kf < e_comp


def test_kalman_estimates_gyro_bias():
    d = imu(seconds=60, seed=1, bias=(0.05, 0.0), bias_walk=0.0)
    acc, _ = accel_angles(d.accel)
    _, b = kalman_tilt(d.gyro[:, 0], acc, d.dt)
    assert b[-500:].mean() == pytest.approx(0.05, abs=0.01)


def test_position_filter_and_outage():
    g = gps_track(seed=2)
    kf, std = kalman_position(g.accel, g.dt, g.gps_t, g.gps, g.t, v0=g.vel[0])
    dr = dead_reckoning(g.accel, g.dt, v0=g.vel[0], p0=g.pos[0])
    assert rmse(kf, g.pos) < 3.0 < rmse(dr, g.pos)
    out = (g.t >= 60) & (g.t < 80)
    assert std[out].max() > std[~out][1000:].max()  # uncertainty grows while GPS is missing
    assert np.mean(np.abs(kf - g.pos) <= 3 * std) > 0.95


def test_gps_has_outage():
    g = gps_track()
    assert not ((g.gps_t >= 60) & (g.gps_t < 80)).any()


@pytest.fixture(scope="module")
def lib():
    lib = cbind.build()
    if lib is None:
        pytest.skip("no C compiler")
    return lib


def test_c_float_matches_python(lib):
    d = imu(seconds=10, seed=4)
    acc, _ = accel_angles(d.accel)
    py = complementary(d.gyro[:, 0], acc, d.dt, 0.98)
    c = cbind.run_float(lib, d.gyro[:, 0], acc, d.dt, 0.98)
    assert np.max(np.abs(c - py)) < 1e-5


def test_c_fixed_point_close_to_float(lib):
    d = imu(seconds=10, seed=4)
    acc, _ = accel_angles(d.accel)
    py = complementary(d.gyro[:, 0], acc, d.dt, 0.98)
    q = cbind.run_q16(lib, d.gyro[:, 0], acc, d.dt, 0.98)
    assert np.max(np.abs(q - py)) < np.deg2rad(0.2)
