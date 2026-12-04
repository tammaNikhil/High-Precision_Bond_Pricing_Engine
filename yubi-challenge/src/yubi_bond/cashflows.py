"""Cash-flow construction from a term sheet at a settlement date.

Time convention
---------------
The discount exponent of each remaining cash flow is measured in *coupon-period
units*: ``exponent = freq * (sum of day-count year fractions from settlement)``.
For regular 30/360 and ACT/ACT-ICMA periods this reproduces the standard
street formula ``w + k`` (``w`` = fraction of the current period remaining).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Tuple

from .daycount import year_fraction
from .schedule import generate_schedule
from .termsheet import TermSheet


@dataclass(frozen=True)
class Cashflows:
    settle: dt.date
    freq: int
    face: float
    amounts: Tuple[float, ...]       # coupon + principal for each remaining period
    exponents: Tuple[float, ...]     # discount exponent in coupon-period units
    pay_dates: Tuple[dt.date, ...]   # business-day adjusted payment dates
    accrued: float                   # accrued interest at settlement (cash)
    outstanding: float               # outstanding principal at settlement


def build_cashflows(ts: TermSheet, settle: dt.date) -> Cashflows:
    if settle < ts.issue:
        raise ValueError("settlement before issue date")
    if settle >= ts.maturity:
        raise ValueError("bond has matured on or before settlement")
    periods = generate_schedule(ts.issue, ts.maturity, ts.freq, ts.calendar, ts.bdc, ts.eom)
    n = len(periods)
    if len(ts.amortization) > n - 1:
        raise ValueError("amortization schedule longer than number of periods - 1")
    f = ts.freq

    balance = ts.face
    amounts, exps, pays = [], [], []
    accrued = 0.0
    outstanding = ts.face
    elapsed = 0.0
    first = True
    for i, p in enumerate(periods):
        paydown = ts.face * ts.amortization[i] if i < len(ts.amortization) else 0.0
        yf = year_fraction(ts.daycount, p.start, p.end, p.ref_start, p.ref_end, f)
        if p.end > settle:
            coupon = balance * ts.coupon_rate * yf
            principal = balance * ts.redemption / 100.0 if i == n - 1 else paydown
            amounts.append(coupon + principal)
            pays.append(p.pay)
            if first:
                y_s = year_fraction(ts.daycount, p.start, settle, p.ref_start, p.ref_end, f)
                elapsed = f * (yf - y_s)
                accrued = balance * ts.coupon_rate * y_s
                outstanding = balance
                first = False
            else:
                elapsed += f * yf
            exps.append(elapsed)
        balance -= paydown
    return Cashflows(settle, f, ts.face, tuple(amounts), tuple(exps), tuple(pays), accrued, outstanding)
