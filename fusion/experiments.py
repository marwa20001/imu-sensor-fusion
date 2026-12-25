"""Run both fusion experiments and write results/ (JSON and plots).

    python -m fusion.experiments
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import cbind
from .filters import (accel_angles, complementary, dead_reckoning, gyro_integrate, kalman_position,
                      kalman_tilt, rmse)
from .simulate import gps_track, imu

DEG = 180 / np.pi


def tilt(seeds=range(5)):
    rows = {"accel_only": [], "gyro_only": [], "complementary_0.98": [], "kalman": []}
    sweep = {a: [] for a in (0.9, 0.95, 0.98, 0.99, 0.995)}
    bias_err = []
    for s in seeds:
        d = imu(seed=s)
        acc_roll, _ = accel_angles(d.accel)
        w = d.gyro[:, 0]
        rows["accel_only"].append(rmse(acc_roll, d.roll) * DEG)
        rows["gyro_only"].append(rmse(gyro_integrate(w, d.dt, acc_roll[0]), d.roll) * DEG)
        for a in sweep:
            sweep[a].append(rmse(complementary(w, acc_roll, d.dt, a), d.roll) * DEG)
        rows["complementary_0.98"].append(sweep[0.98][-1])
        k, b = kalman_tilt(w, acc_roll, d.dt)
        rows["kalman"].append(rmse(k, d.roll) * DEG)
        true_bias = np.mean(d.gyro[:, 0] - np.gradient(d.roll, d.dt))
        bias_err.append(abs(b[-1000:].mean() - true_bias) * DEG)
    return ({k: round(float(np.mean(v)), 2) for k, v in rows.items()},
            {str(a): round(float(np.mean(v)), 2) for a, v in sweep.items()},
            round(float(np.mean(bias_err)), 3))


def position(seeds=range(5)):
    res = {"gps_only": [], "dead_reckoning": [], "kalman": [], "kalman_outage": [], "gps_hold_outage": [],
           "coverage_3sigma": []}
    for s in seeds:
        g = gps_track(seed=s)
        held = np.interp(g.t, g.gps_t, g.gps)  # linear interpolation between fixes
        hold_last = g.gps[np.searchsorted(g.gps_t, g.t, side="right") - 1]
        dr = dead_reckoning(g.accel, g.dt, v0=g.vel[0], p0=g.pos[0])
        kf, std = kalman_position(g.accel, g.dt, g.gps_t, g.gps, g.t, v0=g.vel[0])
        out = (g.t >= 60) & (g.t < 80)
        res["gps_only"].append(rmse(held, g.pos))
        res["dead_reckoning"].append(rmse(dr, g.pos))
        res["kalman"].append(rmse(kf, g.pos))
        res["kalman_outage"].append(rmse(kf[out], g.pos[out]))
        res["gps_hold_outage"].append(rmse(hold_last[out], g.pos[out]))
        res["coverage_3sigma"].append(float(np.mean(np.abs(kf - g.pos) <= 3 * std)))
    return {k: round(float(np.mean(v)), 3) for k, v in res.items()}


def c_check():
    lib = cbind.build()
    if lib is None:
        return {"compiler": False}
    d = imu(seed=0)
    acc_roll, _ = accel_angles(d.accel)
    py = complementary(d.gyro[:, 0], acc_roll, d.dt, 0.98)
    cf = cbind.run_float(lib, d.gyro[:, 0], acc_roll, d.dt, 0.98)
    cq = cbind.run_q16(lib, d.gyro[:, 0], acc_roll, d.dt, 0.98)
    return {"compiler": True, "max_diff_float_vs_python_deg": float(np.max(np.abs(cf - py)) * DEG),
            "max_diff_q16_vs_python_deg": float(np.max(np.abs(cq - py)) * DEG),
            "rmse_q16_vs_truth_deg": rmse(cq, d.roll) * DEG}


def plots(out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = imu(seed=0)
    acc_roll, _ = accel_angles(d.accel)
    k, _ = kalman_tilt(d.gyro[:, 0], acc_roll, d.dt)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    sl = slice(0, 2000)
    ax.plot(d.t[sl], acc_roll[sl] * DEG, color="#bbb", lw=0.6, label="accelerometer only")
    ax.plot(d.t[sl], gyro_integrate(d.gyro[:, 0], d.dt, acc_roll[0])[sl] * DEG, color="#e67e22", lw=1, label="gyro only")
    ax.plot(d.t[sl], k[sl] * DEG, color="#2b6cb0", lw=1.2, label="Kalman")
    ax.plot(d.t[sl], d.roll[sl] * DEG, "k--", lw=1, label="truth")
    ax.set_ylabel("roll (deg)"); ax.set_xlabel("time (s)"); ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "tilt.png", dpi=120); plt.close(fig)

    g = gps_track(seed=0)
    kf, std = kalman_position(g.accel, g.dt, g.gps_t, g.gps, g.t, v0=g.vel[0])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.fill_between(g.t, kf - g.pos - 3 * std, kf - g.pos + 3 * std, color="#2b6cb0", alpha=0.15, label="±3σ")
    ax.plot(g.t, kf - g.pos, color="#2b6cb0", lw=1, label="Kalman error")
    ax.scatter(g.gps_t, g.gps - np.interp(g.gps_t, g.t, g.pos), s=6, color="#888", label="GPS error")
    ax.axvspan(60, 80, color="#f4c542", alpha=0.3, lw=0, label="GPS outage")
    ax.set_ylabel("position error (m)"); ax.set_xlabel("time (s)"); ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "position.png", dpi=120); plt.close(fig)


def main(out="results"):
    o = Path(out)
    o.mkdir(exist_ok=True)
    tilt_rmse, sweep, bias_err = tilt()
    res = {"tilt_rmse_deg": tilt_rmse, "complementary_alpha_sweep_rmse_deg": sweep,
           "kalman_bias_error_deg_per_s": bias_err, "position_rmse_m": position(), "c_implementation": c_check()}
    plots(o)
    (o / "experiments.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
