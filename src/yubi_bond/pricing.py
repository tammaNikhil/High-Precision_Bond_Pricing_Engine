"""Scalar (reference) bond pricing, yield solving and risk measures.

Yields are annualised, compounded ``freq`` times a year (street convention).
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext

from .cashflows import Cashflows, build_cashflows
from .termsheet import TermSheet

Y_LO, Y_HI = -0.5, 5.0   # yield search bracket (decimal)


@dataclass(frozen=True)
class PriceResult:
    dirty: float            # cash dirty price for the bond's face amount
    clean: float            # dirty - accrued
    accrued: float
    clean_per100: float     # clean price per 100 of original face
    dirty_per100: float


@dataclass(frozen=True)
class Risk:
    modified_duration: float
    macaulay_duration: float    # in years
    convexity: float
    dv01: float                 # cash change in dirty value for -1bp yield, whole position


def _base(cfs: Cashflows, y: float) -> float:
    b = 1.0 + y / cfs.freq
    if b <= 0.0:
        raise ValueError("yield too negative: 1 + y/freq must be positive")
    return b


def dirty_from_yield(cfs: Cashflows, y: float) -> float:
    lb = math.log(_base(cfs, y))
    return sum(a * math.exp(-e * lb) for a, e in zip(cfs.amounts, cfs.exponents))


def price_result(cfs: Cashflows, y: float) -> PriceResult:
    d = dirty_from_yield(cfs, y)
    return PriceResult(d, d - cfs.accrued, cfs.accrued,
                       100.0 * (d - cfs.accrued) / cfs.face, 100.0 * d / cfs.face)


def price_from_yield(ts: TermSheet, settle: dt.date, y: float) -> PriceResult:
    return price_result(build_cashflows(ts, settle), y)


def _dirty_and_slope(cfs: Cashflows, y: float):
    b = _base(cfs, y)
    lb = math.log(b)
    p = dp = 0.0
    for a, e in zip(cfs.amounts, cfs.exponents):
        t = a * math.exp(-e * lb)
        p += t
        dp -= t * e / (cfs.freq * b)
    return p, dp


def yield_from_dirty(cfs: Cashflows, dirty: float, tol: float = 1e-14, max_iter: int = 200) -> float:
    """Bracketed Newton: Newton steps, bisection whenever a step leaves the bracket."""
    if not dirty > 0:
        raise ValueError("price must be positive")
    if cfs.exponents[-1] <= 0.0:
        # every cash flow falls at time 0 under the day count (e.g. 30/360: Dec-30 -> Dec-31), so price is
        # independent of yield and the yield is mathematically undefined
        raise ValueError("yield undefined: no time remains to the last cash flow")
    lo, hi = Y_LO, Y_HI
    if not (dirty_from_yield(cfs, hi) <= dirty <= dirty_from_yield(cfs, lo)):
        raise ValueError("price outside the attainable range for yields in [-50%, 500%]")
    tot, e_last = sum(cfs.amounts), max(cfs.exponents[-1], 1e-9)
    y = cfs.freq * ((tot / dirty) ** (1.0 / e_last) - 1.0)
    y = min(max(y, lo + 1e-9), hi - 1e-9)
    for _ in range(max_iter):
        p, dp = _dirty_and_slope(cfs, y)
        err = math.log(p) - math.log(dirty)   # Newton on ln P: near-linear in y => fast convergence
        if err > 0:
            lo = y
        else:
            hi = y
        ynew = y - err * p / dp if dp != 0.0 else float("nan")
        if abs(ynew - y) < tol:
            return ynew
        if not (lo < ynew < hi):
            ynew = 0.5 * (lo + hi)
        y = ynew
    return y


def yield_from_clean(cfs: Cashflows, clean: float) -> float:
    return yield_from_dirty(cfs, clean + cfs.accrued)


def risk(cfs: Cashflows, y: float) -> Risk:
    f = cfs.freq
    b = _base(cfs, y)
    lb = math.log(b)
    p = d1 = d2 = 0.0
    for a, e in zip(cfs.amounts, cfs.exponents):
        t = a * math.exp(-e * lb)
        p += t
        d1 -= t * e / (f * b)
        d2 += t * e * (e + 1.0) / (f * f * b * b)
    mod = -d1 / p
    return Risk(mod, mod * b, d2 / p, -d1 * 1e-4)


def dirty_from_yield_decimal(cfs: Cashflows, y: float, prec: int = 60) -> Decimal:
    """High-precision reference of the discounting step (inputs taken exactly from the floats)."""
    with localcontext() as ctx:
        ctx.prec = prec
        base = Decimal(1) + Decimal(y) / Decimal(cfs.freq)
        total = Decimal(0)
        for a, e in zip(cfs.amounts, cfs.exponents):
            total += Decimal(a) * (base ** (-Decimal(e)))
        return total
