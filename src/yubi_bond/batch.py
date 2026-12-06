"""Vectorised (NumPy) batch engine: compile term sheets once, reprice many times.

Cash flows of all bonds live in flat ragged arrays (CSR layout): ``cf``/``ex`` hold every
cash flow back to back and ``starts`` marks where each bond begins, so memory is
O(total cash flows) with no padding and sums use ``np.add.reduceat``.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

from .cashflows import build_cashflows
from .pricing import Y_HI, Y_LO
from .termsheet import TermSheet


@dataclass(frozen=True)
class BondBatch:
    ids: Tuple[str, ...]
    freq: np.ndarray        # (N,) float64
    face: np.ndarray        # (N,)
    accrued: np.ndarray     # (N,)
    cf: np.ndarray          # (M,) cash amounts
    ex: np.ndarray          # (M,) exponents (coupon-period units)
    starts: np.ndarray      # (N,) int64 offsets into cf/ex
    idx: np.ndarray         # (M,) owning bond index for each cash flow

    def __len__(self) -> int:
        return len(self.ids)


def _compile_serial(sheets: Sequence[TermSheet], settle: dt.date) -> BondBatch:
    cf, ex, starts, idx = [], [], [], []
    freq, face, acc = [], [], []
    for i, ts in enumerate(sheets):
        c = build_cashflows(ts, settle)
        starts.append(len(cf))
        cf.extend(c.amounts)
        ex.extend(c.exponents)
        idx.extend([i] * len(c.amounts))
        freq.append(c.freq)
        face.append(c.face)
        acc.append(c.accrued)
    return BondBatch(
        tuple(t.bond_id for t in sheets), np.array(freq, float), np.array(face, float),
        np.array(acc, float), np.array(cf, float), np.array(ex, float),
        np.array(starts, np.int64), np.array(idx, np.int64))


def concat(parts: Sequence[BondBatch]) -> BondBatch:
    """Concatenate batches in order (offsets/owners re-based) - bitwise equal to a single serial compile."""
    offs = np.cumsum([0] + [len(p.cf) for p in parts[:-1]])
    nb = np.cumsum([0] + [len(p) for p in parts[:-1]])
    return BondBatch(
        tuple(i for p in parts for i in p.ids),
        np.concatenate([p.freq for p in parts]), np.concatenate([p.face for p in parts]),
        np.concatenate([p.accrued for p in parts]), np.concatenate([p.cf for p in parts]),
        np.concatenate([p.ex for p in parts]),
        np.concatenate([p.starts + o for p, o in zip(parts, offs)]),
        np.concatenate([p.idx + n for p, n in zip(parts, nb)]))


def compile_batch(sheets: Sequence[TermSheet], settle: dt.date, workers: int = 1,
                  chunk: int = 5000) -> BondBatch:
    """Compile term sheets into the flat cash-flow layout. ``workers > 1`` compiles chunks in a
    process pool (order-preserving, so the result is identical to the serial compile)."""
    if workers <= 1 or len(sheets) <= chunk:
        return _compile_serial(sheets, settle)
    from concurrent.futures import ProcessPoolExecutor
    parts_in = [sheets[i:i + chunk] for i in range(0, len(sheets), chunk)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_compile_serial, parts_in, [settle] * len(parts_in)))
    return concat(parts)


def _terms(b: BondBatch, y: np.ndarray):
    base = 1.0 + y / b.freq
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        lb = np.log(base)
        t = b.cf * np.exp(-b.ex * lb[b.idx])
    return base, t


def dirty_price(b: BondBatch, y: np.ndarray) -> np.ndarray:
    _, t = _terms(b, np.asarray(y, float))
    return np.add.reduceat(t, b.starts)


def clean_per100(b: BondBatch, y: np.ndarray) -> np.ndarray:
    return 100.0 * (dirty_price(b, y) - b.accrued) / b.face


def risk(b: BondBatch, y: np.ndarray) -> Dict[str, np.ndarray]:
    y = np.asarray(y, float)
    base, t = _terms(b, y)
    e, bi, f = b.ex, base[b.idx], b.freq[b.idx]
    p = np.add.reduceat(t, b.starts)
    d1 = -np.add.reduceat(t * e / (f * bi), b.starts)
    d2 = np.add.reduceat(t * e * (e + 1.0) / (f * f * bi * bi), b.starts)
    mod = -d1 / p
    return {"dirty": p, "modified_duration": mod, "macaulay_duration": mod * base,
            "convexity": d2 / p, "dv01": -d1 * 1e-4}


def solve_yield(b: BondBatch, dirty: np.ndarray, tol: float = 1e-14, max_iter: int = 100
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised bracketed Newton. Returns (yields, ok); ok=False (yield=NaN) where the
    target price is non-positive or outside the price range of the yield bracket."""
    target = np.asarray(dirty, float)
    n = len(b)
    lo = np.full(n, Y_LO)
    hi = np.full(n, Y_HI)
    with np.errstate(invalid="ignore"):
        ok = (target > 0) & (target <= dirty_price(b, lo)) & (target >= dirty_price(b, hi))
    e_raw = b.ex[np.append(b.starts[1:], len(b.cf)) - 1]
    ok &= e_raw > 0.0              # no time to last cash flow => price independent of yield => undefined
    tgt = np.where(ok, target, 1.0)
    e_last = np.maximum(e_raw, 1e-9)
    tot = np.add.reduceat(b.cf, b.starts)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        y = b.freq * ((tot / tgt) ** (1.0 / e_last) - 1.0)
    y = np.clip(np.nan_to_num(y, nan=0.05), Y_LO + 1e-9, Y_HI - 1e-9)
    for _ in range(max_iter):
        base, t = _terms(b, y)
        p = np.add.reduceat(t, b.starts)
        dp = -np.add.reduceat(t * b.ex / (b.freq[b.idx] * base[b.idx]), b.starts)
        # Newton on ln P(y) - ln(target): ln P is near-linear in y, so convergence is fast
        # even for long, high-yield bonds where P(y) itself is strongly convex.
        with np.errstate(invalid="ignore", divide="ignore"):
            err = np.log(p) - np.log(tgt)
        lo = np.where(err > 0, y, lo)
        hi = np.where(err > 0, hi, y)
        with np.errstate(invalid="ignore", divide="ignore"):
            ynew = y - err / (dp / p)
        # a Newton step below tol is accepted even on the bracket edge (noise-floor residuals)
        bad = ~((ynew > lo) & (ynew < hi)) & ~(np.abs(ynew - y) < tol)
        ynew = np.where(bad, 0.5 * (lo + hi), ynew)
        step = np.abs(ynew - y)
        y = ynew
        if np.max(step[ok], initial=0.0) < tol:
            break
    return np.where(ok, y, np.nan), ok
