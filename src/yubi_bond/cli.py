"""Command-line interface.

  python -m yubi_bond run   [--n N] [--seed S] [--input terms.csv] [--out DIR]
  python -m yubi_bond quote --coupon 8 --freq 2 --issue 2023-01-15 --maturity 2030-01-15
                            --settle 2026-06-30 (--yield 7.5 | --clean 101.2) [--daycount 30/360US]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

from . import batch as B
from .benchmark import batch_throughput, env_info, single_bond_latency
from .calendars import BusinessDayConvention, Calendar
from .cashflows import build_cashflows
from .curve import dirty_from_curve, z_spread
from .datagen import DEFAULT_VALUATION, generate_termsheets, generate_yields, sample_curve
from .daycount import DayCount
from .elasticity import LogitDemand, calibrate_logit, yield_elasticity
from .pricing import dirty_from_yield, dirty_from_yield_decimal, price_result, risk, yield_from_clean
from .termsheet import TermSheet, read_termsheets_csv, write_termsheets_csv


def cmd_quote(a: argparse.Namespace) -> int:
    ts = TermSheet("QUOTE", a.face, a.coupon / 100.0, a.freq, dt.date.fromisoformat(a.issue),
                   dt.date.fromisoformat(a.maturity), DayCount(a.daycount),
                   BusinessDayConvention(a.bdc), Calendar.named(a.calendar))
    settle = dt.date.fromisoformat(a.settle)
    cfs = build_cashflows(ts, settle)
    y = a.yield_pct / 100.0 if a.yield_pct is not None else yield_from_clean(cfs, a.clean / 100.0 * a.face)
    pr, rk = price_result(cfs, y), risk(cfs, y)
    print(f"yield            {y * 100:.6f} %")
    print(f"clean price      {pr.clean_per100:.6f}")
    print(f"dirty price      {pr.dirty_per100:.6f}")
    print(f"accrued interest {pr.accrued:.6f} (cash on face {a.face:,.0f})")
    print(f"mod. duration    {rk.modified_duration:.6f}   macaulay {rk.macaulay_duration:.6f}")
    print(f"convexity        {rk.convexity:.6f}   DV01 {rk.dv01:.4f}")
    print("cash flows:")
    for d, amt in zip(cfs.pay_dates, cfs.amounts):
        print(f"  {d}  {amt:,.4f}")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    os.makedirs(a.out, exist_ok=True)
    settle = DEFAULT_VALUATION
    sheets = read_termsheets_csv(a.input) if a.input else generate_termsheets(a.n, a.seed, settle)
    write_termsheets_csv(os.path.join(a.out, "termsheets.csv"), sheets)
    yields = generate_yields(sheets, a.seed + 4, settle)
    res: dict = {"env": env_info(), "settlement": settle.isoformat(), "bonds": len(sheets), "seed": a.seed}
    print(f"[1/6] {len(sheets):,} term sheets, settlement {settle}")

    # 2. batch throughput + round trip
    res["throughput"] = batch_throughput(sheets, yields, settle)
    th = res["throughput"]
    print(f"[2/6] batch: compile {th['compile_bonds_per_s']:,.0f}/s | price {th['price_bonds_per_s']:,.0f}/s | "
          f"yield-solve {th['solve_bonds_per_s']:,.0f}/s | round-trip max |dy| {th['roundtrip_max_abs_yield_err']:.2e}")

    # 3. parity: batch vs scalar vs Decimal
    k = min(len(sheets), 1000)
    bb = B.compile_batch(sheets[:k], settle)
    vb = B.dirty_price(bb, yields[:k])
    sc, dec = [], []
    for i in range(k):
        cfs = build_cashflows(sheets[i], settle)
        sc.append(dirty_from_yield(cfs, float(yields[i])))
        if i < 200:
            dec.append(float(dirty_from_yield_decimal(cfs, float(yields[i]))))
    sc = np.array(sc)
    dec = np.array(dec)
    res["parity"] = {"batch_vs_scalar_max_rel": float(np.max(np.abs(vb - sc) / sc)),
                     "scalar_vs_decimal_max_rel": float(np.max(np.abs(sc[:200] - dec) / dec)),
                     "deterministic_rerun_bitwise_equal": bool(np.array_equal(vb, B.dirty_price(bb, yields[:k])))}
    print(f"[3/6] parity: batch-vs-scalar {res['parity']['batch_vs_scalar_max_rel']:.1e}, "
          f"scalar-vs-Decimal {res['parity']['scalar_vs_decimal_max_rel']:.1e}, "
          f"bitwise deterministic={res['parity']['deterministic_rerun_bitwise_equal']}")

    # 4. curve bootstrap + z-spread
    curve = sample_curve(settle)
    zs = []
    for ts, y in list(zip(sheets, yields))[:300]:
        cfs = build_cashflows(ts, settle)
        pc = dirty_from_curve(cfs, curve)
        m = dirty_from_yield(cfs, float(y))
        z = z_spread(cfs, curve, m)
        zs.append((z, abs(dirty_from_curve(cfs, curve, z) - m) / m, pc / m))
    zarr = np.array(zs)
    res["curve"] = {"nodes": len(curve.t) - 1, "zspread_bp_median": float(np.median(zarr[:, 0]) * 1e4),
                    "zspread_reprice_max_rel_err": float(zarr[:, 1].max())}
    print(f"[4/6] curve: {res['curve']['nodes']} bootstrapped nodes; median z-spread "
          f"{res['curve']['zspread_bp_median']:.1f} bp; reprice err {res['curve']['zspread_reprice_max_rel_err']:.1e}")

    # 5. elasticity on one bond: synthetic observations -> calibrate -> elasticity at market price
    ts0, y0 = sheets[0], float(yields[0])
    cfs0 = build_cashflows(ts0, settle)
    pr0 = price_result(cfs0, y0)
    truth = LogitDemand(a=-0.08 * (pr0.clean_per100 + 5.0), b=0.08, capacity=1000.0)   # 50% take-up at clean+5
    rng = np.random.default_rng(a.seed + 99)
    prices = pr0.clean_per100 + np.linspace(-15, 15, 41)
    qty = np.array([truth.quantity(p) for p in prices]) * rng.lognormal(0, 0.03, prices.size)
    fit = calibrate_logit(list(prices), list(qty), 1000.0)
    e_p = fit.elasticity(pr0.clean_per100)
    rk0 = risk(cfs0, y0)
    res["elasticity"] = {"bond": ts0.bond_id, "clean_price": pr0.clean_per100, "b_true": truth.b, "b_fit": fit.b,
                         "price_elasticity": e_p, "yield_elasticity": yield_elasticity(e_p, rk0.modified_duration, y0),
                         "revenue_max_price": fit.revenue_max_price()}
    print(f"[5/6] elasticity: b_fit={fit.b:.4f} (true {truth.b}); e_P={e_p:.3f}; revenue-max price "
          f"{res['elasticity']['revenue_max_price']:.2f}")

    # 6. single-bond latency
    res["latency_us"] = single_bond_latency(sheets, yields, settle)
    lt = res["latency_us"]["price_only_us"]
    print(f"[6/6] scalar latency (price only): p50 {lt['p50']:.1f}us p95 {lt['p95']:.1f}us p99 {lt['p99']:.1f}us")

    res["wall_clock_s"] = time.perf_counter() - t_start
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"done in {res['wall_clock_s']:.1f}s -> {a.out}/results.json")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="yubi_bond")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="end-to-end demo + benchmarks on synthetic or supplied data")
    r.add_argument("--n", type=int, default=int(os.environ.get("YUBI_N", 100000)))
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--input")
    r.add_argument("--out", default="out")
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("quote", help="price a single bond")
    q.add_argument("--face", type=float, default=100.0)
    q.add_argument("--coupon", type=float, required=True, help="percent")
    q.add_argument("--freq", type=int, required=True)
    q.add_argument("--issue", required=True)
    q.add_argument("--maturity", required=True)
    q.add_argument("--settle", required=True)
    q.add_argument("--daycount", default="30/360US")
    q.add_argument("--bdc", default="MODIFIED_FOLLOWING")
    q.add_argument("--calendar", default="WEEKENDS")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--yield", dest="yield_pct", type=float, help="percent")
    g.add_argument("--clean", type=float, help="clean price per 100")
    q.set_defaults(fn=cmd_quote)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
