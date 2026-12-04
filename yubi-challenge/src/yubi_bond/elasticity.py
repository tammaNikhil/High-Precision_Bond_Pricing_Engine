"""Price elasticity of demand for a bond issue.

Demand model (logistic / logit take-up of an issue of ``capacity`` units):

    Q(P) = capacity / (1 + exp(a + b * P))          b > 0  (higher price => less demand)
    elasticity  e(P) = (dQ/dP) * P / Q = -b * P * (1 - Q/capacity)

Calibration is closed-form OLS on the log-odds:  ln(Q/(capacity-Q)) = -a - b*P.
Revenue R(P) = P*Q(P) is maximised where e(P) = -1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LogitDemand:
    a: float
    b: float
    capacity: float

    def quantity(self, price: float) -> float:
        return self.capacity / (1.0 + math.exp(self.a + self.b * price))

    def elasticity(self, price: float) -> float:
        share = self.quantity(price) / self.capacity
        return -self.b * price * (1.0 - share)

    def revenue_max_price(self, lo: float = 1e-6, hi: float = 1e4) -> float:
        """Price where elasticity = -1 (bisection; revenue is increasing while |e|<1)."""
        g = lambda p: -self.elasticity(p) - 1.0   # <0 below the optimum, >0 above
        if g(lo) > 0:
            return lo
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if g(mid) < 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def calibrate_logit(prices: Sequence[float], quantities: Sequence[float], capacity: float) -> LogitDemand:
    if len(prices) != len(quantities) or len(prices) < 2:
        raise ValueError("need >= 2 equal-length observations")
    xs, ys = [], []
    for p, q in zip(prices, quantities):
        if not 0.0 < q < capacity:
            raise ValueError("quantities must lie strictly in (0, capacity)")
        xs.append(float(p))
        ys.append(math.log(q / (capacity - q)))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("prices must not be all equal")
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx   # = -b
    intercept = my - slope * mx                                       # = -a
    return LogitDemand(a=-intercept, b=-slope, capacity=capacity)


def yield_elasticity(price_elasticity: float, modified_duration: float, y: float) -> float:
    """Elasticity of demand w.r.t. *yield*: e_y = e_P * (dP/dy)(y/P) = e_P * (-D_mod * y)."""
    return price_elasticity * (-modified_duration * y)
