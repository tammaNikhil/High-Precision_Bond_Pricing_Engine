import datetime as dt
import random

from yubi_bond.calendars import BusinessDayConvention, Calendar
from yubi_bond.daycount import DayCount
from yubi_bond.termsheet import TermSheet

SETTLE = dt.date(2026, 6, 30)


def random_termsheet(rng: random.Random, i: int = 0, settle: dt.date = SETTLE, **over) -> TermSheet:
    remaining = rng.randint(30, 25 * 365)
    age = rng.randint(0, 6 * 365)
    kw = dict(
        bond_id=f"R{i}", face=rng.choice([100.0, 1e5, 1e6]),
        coupon_rate=rng.choice([0.0, 0.01, 0.0625, 0.08, 0.1175]),
        freq=rng.choice([1, 2, 4, 12]),
        issue=settle - dt.timedelta(days=age), maturity=settle + dt.timedelta(days=remaining),
        daycount=rng.choice(list(DayCount)), bdc=rng.choice(list(BusinessDayConvention)),
        calendar=rng.choice([Calendar.named("WEEKENDS"), Calendar.named("IN-ILLUSTRATIVE")]),
        eom=rng.random() < 0.5)
    kw.update(over)
    return TermSheet(**kw)
