"""Benchmark harness: single-bond latency percentiles and batch throughput."""
from __future__ import annotations

import datetime as dt
import os
import platform
import time
from typing import Dict, List

import numpy as np

from . import batch as B
from .cashflows import build_cashflows
from .pricing import dirty_from_yield, risk as scalar_risk, yield_from_dirty
from .termsheet import TermSheet


def _pct(xs: List[float]) -> Dict[str, float]:
    a = np.array(xs)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def env_info() -> Dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "system": platform.system(),
            "processor": platform.processor() or "n/a"}


def single_bond_latency(sheets: List[TermSheet], yields: np.ndarray, settle: dt.date, calls: int = 3000
                        ) -> Dict[str, Dict[str, float]]:
    """Per-call latency in microseconds for the scalar engine (cold path = build + price)."""
    cold, warm, solve = [], [], []
    for ts, y in zip(sheets[:calls], yields[:calls]):
        t0 = time.perf_counter_ns()
        cfs = build_cashflows(ts, settle)
        t1 = time.perf_counter_ns()
        p = dirty_from_yield(cfs, float(y))
        t2 = time.perf_counter_ns()
        yield_from_dirty(cfs, p)
        t3 = time.perf_counter_ns()
        cold.append((t2 - t0) / 1e3)
        warm.append((t2 - t1) / 1e3)
        solve.append((t3 - t2) / 1e3)
    return {"build_plus_price_us": _pct(cold), "price_only_us": _pct(warm), "yield_solve_us": _pct(solve)}


def batch_throughput(sheets: List[TermSheet], yields: np.ndarray, settle: dt.date, repeats: int = 5,
                     workers: int = 0) -> Dict[str, float]:
    workers = workers or min(os.cpu_count() or 1, 8)
    t0 = time.perf_counter()
    bb = B.compile_batch(sheets, settle)
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    bp = B.compile_batch(sheets, settle, workers=workers)
    t_compile_par = time.perf_counter() - t0
    assert np.array_equal(bb.cf, bp.cf) and np.array_equal(bb.ex, bp.ex), "parallel compile diverged"

    def timed(fn):
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t)
        return float(np.median(ts)), out

    t_price, dirty = timed(lambda: B.dirty_price(bb, yields))
    t_risk, _ = timed(lambda: B.risk(bb, yields))
    t_solve, (ys, ok) = timed(lambda: B.solve_yield(bb, dirty))
    n = len(sheets)
    return {
        "bonds": n, "cashflows": int(len(bb.cf)),
        "compile_s": t_compile, "compile_bonds_per_s": n / t_compile,
        "compile_parallel_workers": workers, "compile_parallel_s": t_compile_par,
        "compile_parallel_bonds_per_s": n / t_compile_par,
        "price_s": t_price, "price_bonds_per_s": n / t_price,
        "risk_s": t_risk, "risk_bonds_per_s": n / t_risk,
        "solve_s": t_solve, "solve_bonds_per_s": n / t_solve,
        "solve_ok_fraction": float(np.mean(ok)),
        "roundtrip_max_abs_yield_err": float(np.nanmax(np.abs(ys - yields))),
    }
