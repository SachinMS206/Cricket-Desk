"""Compile and call core.cpp. Needs a C++ compiler. The Python version in kernel.py works without one."""

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("core.cpp")
LIMIT, STEP, STEPS = 20, 0.25, 49  # positions -20 to 20 lots; half-spreads 0 to 12 points


def library():
    tag = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    built = Path(tempfile.gettempdir()) / f"cricketdesk-{tag}.so"
    if not built.exists():
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(SOURCE), "-o", str(built)], check=True)
    return ctypes.CDLL(str(built))


def _in(a):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _bytes(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))


def prices(q1, q2):
    """Same answer as kernel.chase_prices and kernel.first_innings_prices."""
    u, v = np.empty((308, 121, 11)), np.empty((301, 121, 11))
    q1, q2 = np.ascontiguousarray(q1, np.float64), np.ascontiguousarray(q2, np.float64)
    library().prices(_in(q1), _in(q2), _in(u), _in(v))
    return u, v


def quotes(q1, q2, u, v, risk, arrival=0.6, courtsider=0.08, views=2.5):
    """Best half-spreads in points: ask and bid, each [innings, runs or needed, balls - 1, wickets, position]."""
    arrays = [np.ascontiguousarray(a, np.float64) for a in (q1, q2, u, v)]
    shape = (2, 301, 120, 10, 2 * LIMIT + 1)
    ask, bid = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    c = ctypes.c_double
    library().quotes(
        *map(_in, arrays), LIMIT, c(risk), c(arrival), c(courtsider), c(views), c(STEP), STEPS, _bytes(ask), _bytes(bid)
    )
    return ask, bid
