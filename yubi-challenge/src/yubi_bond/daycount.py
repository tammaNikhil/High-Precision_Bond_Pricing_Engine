"""Day-count conventions (year fractions between two dates).

All functions are pure and deterministic. Supported conventions:

* 30/360 US (NASD / "Bond Basis" with end-of-February rules)
* 30E/360 (Eurobond basis)
* ACT/360, ACT/365F
* ACT/ACT ISDA  (splits the interval at calendar-year boundaries)
* ACT/ACT ICMA  (needs the reference coupon period and frequency)
"""
from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Optional


class DayCount(str, Enum):
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month == 2:
        return 29 if is_leap(year) else 28
    return 30 if month in (4, 6, 9, 11) else 31


def is_last_day_of_month(d: dt.date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def _is_last_feb(d: dt.date) -> bool:
    return d.month == 2 and is_last_day_of_month(d)


def days_30_360_us(d1: dt.date, d2: dt.date) -> int:
    dd1, dd2 = d1.day, d2.day
    if _is_last_feb(d1) and _is_last_feb(d2):
        dd2 = 30
    if _is_last_feb(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def days_30e_360(d1: dt.date, d2: dt.date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: dt.date, d2: dt.date) -> float:
    if d2 < d1:
        return -_act_act_isda(d2, d1)
    if d1 == d2:
        return 0.0
    y1, y2 = d1.year, d2.year
    if y1 == y2:
        return (d2 - d1).days / (366 if is_leap(y1) else 365)
    first = (dt.date(y1 + 1, 1, 1) - d1).days / (366 if is_leap(y1) else 365)
    last = (d2 - dt.date(y2, 1, 1)).days / (366 if is_leap(y2) else 365)
    return first + (y2 - y1 - 1) + last


def year_fraction(
    dc: DayCount,
    d1: dt.date,
    d2: dt.date,
    ref_start: Optional[dt.date] = None,
    ref_end: Optional[dt.date] = None,
    freq: Optional[int] = None,
) -> float:
    """Year fraction from d1 to d2 under convention ``dc``.

    ``ref_start``/``ref_end``/``freq`` are only used by ACT/ACT-ICMA, where the
    fraction is ``days / (freq * days_in_reference_period)``.
    """
    if dc is DayCount.THIRTY_360_US:
        return days_30_360_us(d1, d2) / 360.0
    if dc is DayCount.THIRTY_E_360:
        return days_30e_360(d1, d2) / 360.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and freq")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("ACT/ACT-ICMA reference period must be positive")
        return (d2 - d1).days / (freq * ref_days)
    raise ValueError(f"unsupported day count {dc!r}")
