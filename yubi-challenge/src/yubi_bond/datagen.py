"""Seeded synthetic market + term-sheet generator (no lookup tables: everything is sampled)."""
from __future__ import annotations

import datetime as dt
from typing import List, Tuple

import numpy as np

from .calendars import BusinessDayConvention, Calendar
from .curve import ZeroCurve
from .daycount import DayCount
from .schedule import generate_schedule
from .termsheet import TermSheet

DEFAULT_VALUATION = dt.date(2026, 6, 30)


def generate_termsheets(n: int, seed: int = 7, valuation: dt.date = DEFAULT_VALUATION) -> List[TermSheet]:
    rng = np.random.default_rng(seed)
    dcs, bdcs = list(DayCount), list(BusinessDayConvention)
    cals = [Calendar.named("WEEKENDS"), Calendar.named("IN-ILLUSTRATIVE")]
    out: List[TermSheet] = []
    for i in range(n):
        remaining = int(rng.integers(40, 30 * 365))
        age = int(rng.integers(0, 8 * 365))
        maturity = valuation + dt.timedelta(days=remaining)
        issue = valuation - dt.timedelta(days=age)
        freq = int(rng.choice([1, 2, 4, 12], p=[0.3, 0.45, 0.15, 0.10]))
        coupon = 0.0 if rng.random() < 0.05 else round(float(rng.uniform(0.01, 0.12)) * 400) / 400
        amort: Tuple[float, ...] = ()
        if rng.random() < 0.08:
            npd = len(generate_schedule(issue, maturity, freq, Calendar(), BusinessDayConvention.UNADJUSTED))
            m = min(npd - 1, 8)
            amort = tuple([0.4 / m] * m) if m > 0 else ()
        out.append(TermSheet(
            bond_id=f"BOND{i:07d}", face=float(rng.choice([1e5, 1e6, 1e7])), coupon_rate=coupon,
            freq=freq, issue=issue, maturity=maturity, daycount=dcs[int(rng.integers(len(dcs)))],
            bdc=bdcs[int(rng.integers(len(bdcs)))], calendar=cals[int(rng.integers(2))],
            eom=bool(rng.integers(2)), amortization=amort,
            redemption=100.0))
    return out


def generate_yields(sheets: List[TermSheet], seed: int = 11, valuation: dt.date = DEFAULT_VALUATION) -> np.ndarray:
    """Market yields: upward-sloping base curve + lognormal credit spread (decimal)."""
    rng = np.random.default_rng(seed)
    years = np.array([(t.maturity - valuation).days / 365.0 for t in sheets])
    base = 0.060 + 0.012 * np.log1p(years)
    spread = rng.lognormal(mean=np.log(0.012), sigma=0.6, size=len(sheets))
    return base + spread


def sample_curve(valuation: dt.date = DEFAULT_VALUATION) -> ZeroCurve:
    tenors = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
    par = [0.0610 + 0.012 * float(np.log1p(t)) * 0.9 for t in tenors]
    return ZeroCurve.bootstrap_par(valuation, tenors, par, freq=2)
