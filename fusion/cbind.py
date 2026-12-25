"""Build the C filter as a shared library with the system compiler and call it via ctypes."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "c" / "complementary.c"


def build() -> ctypes.CDLL | None:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        return None
    out = Path(tempfile.mkdtemp()) / "libcomp.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", "-std=c99", str(SRC), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    f32p, i32p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)
    lib.comp_run.argtypes = [f32p, f32p, ctypes.c_int, ctypes.c_float, ctypes.c_float, f32p]
    lib.comp_run.restype = ctypes.c_float
    lib.comp_run_q16.argtypes = [i32p, i32p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32, i32p]
    lib.comp_run_q16.restype = ctypes.c_int32
    return lib


def run_float(lib, rates, acc, dt, alpha):
    r, a = np.ascontiguousarray(rates, np.float32), np.ascontiguousarray(acc, np.float32)
    out = np.empty_like(r)
    p = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))  # noqa: E731
    lib.comp_run(p(r), p(a), len(r), dt, alpha, p(out))
    return out


def run_q16(lib, rates, acc, dt, alpha):
    q = lambda x: np.ascontiguousarray(np.round(np.asarray(x) * 65536), np.int32)  # noqa: E731
    r, a = q(rates), q(acc)
    out = np.empty_like(r)
    p = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))  # noqa: E731
    lib.comp_run_q16(p(r), p(a), len(r), int(round(dt * 65536)), int(round(alpha * 65536)), p(out))
    return out / 65536.0
