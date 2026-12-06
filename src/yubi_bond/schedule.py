"""Coupon schedule generation (backward from maturity, short-first-stub aware)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import List

from .calendars import BusinessDayConvention, Calendar, add_months
from .daycount import is_last_day_of_month

VALID_FREQ = (1, 2, 4, 12)


@dataclass(frozen=True)
class Period:
    start: dt.date      # accrual start (unadjusted)
    end: dt.date        # accrual end (unadjusted)
    ref_start: dt.date  # reference (regular) period start, for ACT/ACT-ICMA
    ref_end: dt.date
    pay: dt.date        # payment date after business-day adjustment


def generate_schedule(
    issue: dt.date,
    maturity: dt.date,
    freq: int,
    calendar: Calendar,
    bdc: BusinessDayConvention,
    eom: bool = True,
) -> List[Period]:
    if freq not in VALID_FREQ:
        raise ValueError(f"freq must be one of {VALID_FREQ}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue")
    step = 12 // freq
    eom_roll = eom and is_last_day_of_month(maturity)

    ascending = [maturity]          # nominal coupon dates strictly after issue
    k = 1
    while True:
        d = add_months(maturity, -k * step, anchor_day=maturity.day, eom=eom_roll)
        if d <= issue:
            pre = d                 # nominal date at/before issue (stub reference)
            break
        ascending.append(d)
        k += 1
    ascending.reverse()

    starts = [issue] + ascending[:-1]
    periods: List[Period] = []
    for i, (s, e) in enumerate(zip(starts, ascending)):
        rs = pre if i == 0 else s   # equals issue when there is no stub
        periods.append(Period(s, e, rs, e, calendar.adjust(e, bdc)))
    return periods
