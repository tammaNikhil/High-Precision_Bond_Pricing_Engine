"""Business-day calendars, adjustment conventions and month arithmetic."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, Tuple

from .daycount import days_in_month


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True)
class Calendar:
    """Weekend + holiday calendar.

    ``holidays`` are one-off dates; ``recurring`` are (month, day) pairs that
    repeat every year. Weekend days use Python's ``weekday()`` (Mon=0).
    """

    name: str = "WEEKENDS"
    holidays: FrozenSet[dt.date] = frozenset()
    recurring: FrozenSet[Tuple[int, int]] = frozenset()
    weekend: FrozenSet[int] = frozenset({5, 6})

    def is_business_day(self, d: dt.date) -> bool:
        return (
            d.weekday() not in self.weekend
            and d not in self.holidays
            and (d.month, d.day) not in self.recurring
        )

    def adjust(self, d: dt.date, bdc: BusinessDayConvention) -> dt.date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        one = dt.timedelta(days=1)
        if bdc in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            r = d
            while not self.is_business_day(r):
                r += one
            if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and r.month != d.month:
                r = d
                while not self.is_business_day(r):
                    r -= one
            return r
        r = d
        while not self.is_business_day(r):
            r -= one
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING and r.month != d.month:
            r = d
            while not self.is_business_day(r):
                r += one
        return r

    @staticmethod
    def named(name: str) -> "Calendar":
        key = name.upper()
        if key == "WEEKENDS":
            return Calendar()
        if key == "IN-ILLUSTRATIVE":
            # Illustrative fixed-date Indian holidays (Republic Day, Independence
            # Day, Gandhi Jayanti, Christmas). Real deployments load an official list.
            return Calendar("IN-ILLUSTRATIVE", recurring=frozenset({(1, 26), (8, 15), (10, 2), (12, 25)}))
        raise ValueError(f"unknown calendar {name!r}")


def add_months(d: dt.date, n: int, anchor_day: int | None = None, eom: bool = False) -> dt.date:
    """Add ``n`` months. ``anchor_day`` avoids day-of-month drift; ``eom`` snaps to month end."""
    total = d.year * 12 + (d.month - 1) + n
    y, m0 = divmod(total, 12)
    m = m0 + 1
    dim = days_in_month(y, m)
    day = dim if eom else min(anchor_day or d.day, dim)
    return dt.date(y, m, day)
