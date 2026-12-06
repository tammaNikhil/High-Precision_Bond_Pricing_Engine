"""Term-sheet model, validation and CSV I/O."""
from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from .calendars import BusinessDayConvention, Calendar
from .daycount import DayCount
from .schedule import VALID_FREQ


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    face: float
    coupon_rate: float                      # annual, decimal (0.08 = 8%)
    freq: int                               # coupons per year: 1, 2, 4 or 12
    issue: dt.date
    maturity: dt.date
    daycount: DayCount = DayCount.THIRTY_360_US
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: Calendar = Calendar()
    eom: bool = True
    amortization: Tuple[float, ...] = ()    # fraction of original face repaid at the end of period i
    redemption: float = 100.0               # % of outstanding principal paid at maturity

    def __post_init__(self) -> None:
        if not self.face > 0:
            raise ValueError("face must be positive")
        if not 0.0 <= self.coupon_rate < 1.0:
            raise ValueError("coupon_rate must be in [0, 1)")
        if self.freq not in VALID_FREQ:
            raise ValueError(f"freq must be one of {VALID_FREQ}")
        if self.maturity <= self.issue:
            raise ValueError("maturity must be after issue")
        if any(a < 0 or a > 1 for a in self.amortization) or sum(self.amortization) > 1 + 1e-12:
            raise ValueError("amortization fractions must be in [0,1] and sum to <= 1")
        if not self.redemption > 0:
            raise ValueError("redemption must be positive")


_COLS = ["bond_id", "face", "coupon_rate", "freq", "issue", "maturity", "daycount",
         "bdc", "calendar", "eom", "amortization", "redemption"]


def write_termsheets_csv(path: str, sheets: Iterable[TermSheet]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_COLS)
        for t in sheets:
            w.writerow([t.bond_id, repr(t.face), repr(t.coupon_rate), t.freq, t.issue.isoformat(),
                        t.maturity.isoformat(), t.daycount.value, t.bdc.value, t.calendar.name,
                        int(t.eom), ";".join(repr(a) for a in t.amortization), repr(t.redemption)])


def read_termsheets_csv(path: str) -> List[TermSheet]:
    out: List[TermSheet] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            amort = tuple(float(x) for x in row["amortization"].split(";") if x)
            out.append(TermSheet(
                bond_id=row["bond_id"], face=float(row["face"]), coupon_rate=float(row["coupon_rate"]),
                freq=int(row["freq"]), issue=dt.date.fromisoformat(row["issue"]),
                maturity=dt.date.fromisoformat(row["maturity"]), daycount=DayCount(row["daycount"]),
                bdc=BusinessDayConvention(row["bdc"]), calendar=Calendar.named(row["calendar"]),
                eom=bool(int(row["eom"])), amortization=amort, redemption=float(row["redemption"])))
    return out
