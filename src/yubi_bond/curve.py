"""Zero-coupon discount curve (log-linear discount factors) and curve-based pricing."""
from __future__ import annotations

import bisect
import datetime as dt
import math
from typing import Sequence

from .cashflows import Cashflows


class ZeroCurve:
    """Continuously compounded zero curve; ``ln DF`` is linear in time between nodes
    (piecewise-flat forwards) and extrapolated with the last forward rate."""

    def __init__(self, valuation: dt.date, times: Sequence[float], zero_rates: Sequence[float]):
        if len(times) != len(zero_rates) or not times:
            raise ValueError("times and zero_rates must be non-empty and equal length")
        if any(b <= a for a, b in zip(times, times[1:])) or times[0] <= 0:
            raise ValueError("times must be strictly increasing and positive")
        self.valuation = valuation
        self.t = [0.0] + [float(x) for x in times]
        self.lndf = [0.0] + [-float(z) * float(t) for z, t in zip(zero_rates, times)]

    def ln_df(self, t: float) -> float:
        if t <= 0.0:
            return 0.0
        ts, ls = self.t, self.lndf
        if t >= ts[-1]:
            if len(ts) < 3:
                slope = ls[-1] / ts[-1]
            else:
                slope = (ls[-1] - ls[-2]) / (ts[-1] - ts[-2])
            return ls[-1] + slope * (t - ts[-1])
        i = bisect.bisect_right(ts, t)
        w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
        return ls[i - 1] + w * (ls[i] - ls[i - 1])

    def df(self, t: float) -> float:
        return math.exp(self.ln_df(t))

    def zero_rate(self, t: float) -> float:
        return -self.ln_df(t) / t

    def shifted(self, bump: float) -> "ZeroCurve":
        """Parallel shift of zero rates (continuous) by ``bump``."""
        return ZeroCurve(self.valuation, self.t[1:], [-l / t + bump for l, t in zip(self.lndf[1:], self.t[1:])])

    @staticmethod
    def bootstrap_par(valuation: dt.date, tenors: Sequence[float], par_yields: Sequence[float],
                      freq: int = 2) -> "ZeroCurve":
        """Bootstrap from par yields (periodic compounding ``freq``). Tenors must be multiples of 1/freq.
        Each node solves  1 = (c/f) * sum DF(j/f) + DF(T)  by bisection on ln DF(T)."""
        nodes_t: list[float] = []
        nodes_z: list[float] = []
        for T, c in zip(tenors, par_yields):
            n = round(T * freq)
            if abs(n - T * freq) > 1e-9:
                raise ValueError("tenor must be a multiple of the coupon period")

            def residual(x: float) -> float:
                cur = ZeroCurve(valuation, nodes_t + [T], nodes_z + [-x / T])
                return (c / freq) * sum(cur.df(j / freq) for j in range(1, n + 1)) + math.exp(x) - 1.0

            lo, hi = -10.0, 1.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if residual(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            nodes_t.append(float(T))
            nodes_z.append(-(0.5 * (lo + hi)) / T)
        return ZeroCurve(valuation, nodes_t, nodes_z)


def dirty_from_curve(cfs: Cashflows, curve: ZeroCurve, spread: float = 0.0) -> float:
    total = 0.0
    for a, pay in zip(cfs.amounts, cfs.pay_dates):
        t = max((pay - curve.valuation).days / 365.0, 0.0)
        total += a * curve.df(t) * math.exp(-spread * t)
    return total


def z_spread(cfs: Cashflows, curve: ZeroCurve, dirty: float, lo: float = -0.5, hi: float = 2.0) -> float:
    if not dirty_from_curve(cfs, curve, hi) <= dirty <= dirty_from_curve(cfs, curve, lo):
        raise ValueError("price outside attainable z-spread range")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dirty_from_curve(cfs, curve, mid) > dirty:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
