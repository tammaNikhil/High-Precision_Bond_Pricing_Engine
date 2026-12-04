# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput bond pricing: term sheets -> schedules -> cash flows -> price / yield / risk,
curve-based valuation, and a price-elasticity-of-demand model. Pure Python 3.12 + NumPy (only dependency, pinned).

## Run it (pick one - recruiters need nothing pre-installed except Python 3 *or* Docker)

```bash
make run          # needs only Python 3.12: auto-creates .venv and installs the pinned requirements, then runs (~30-40 s)
make test         # 70 tests, same bootstrap
# or, with only Docker installed:
docker build -t yubi-bond . && docker run --rm yubi-bond
# or, zero local setup: open the repo in GitHub Codespaces (.devcontainer) and run `make run`
```

CI (`.github/workflows/ci.yml`) runs tests, `make run` and the Docker build on every push; see the Actions tab for logs and `results.json`.

`run` generates a seeded 100k-bond synthetic workload, prices it, inverts prices back to yields, cross-checks
batch vs scalar vs 60-digit `Decimal`, bootstraps a curve + z-spreads, calibrates demand elasticity, benchmarks
latency/throughput and writes `out/results.json` and `out/termsheets.csv`.
Other commands: `make test` (70 tests), `make quote` (single bond), `YUBI_N=20000 make run` (smaller workload),
`python -m yubi_bond run --input my_terms.csv` (your own term sheets; columns as in `out/termsheets.csv`).

## Execution flow

```
TermSheet (validated, frozen)
   -> schedule.generate_schedule   backward from maturity, EOM roll, short first stub, business-day adjust
   -> cashflows.build_cashflows    coupon = balance * rate * yearfrac, amortisation, accrued, exponents
        |-> pricing.*               scalar reference engine (price, bracketed-Newton yield, duration/convexity/DV01, Decimal)
        |-> curve.*                 bootstrap par curve, log-linear DF, curve price, z-spread
        '-> batch.compile_batch     flat CSR arrays  -> batch.dirty_price / risk / solve_yield (NumPy, vectorised)
elasticity.*   logit demand, closed-form calibration, elasticity, revenue-maximising price, yield-elasticity
```

## Conventions (explicit, so they can be audited)

* Yield: annualised, compounded at the coupon frequency. `dirty = sum CF_k * (1 + y/f)^(-e_k)`,
  `e_k = f * (sum of day-count year fractions from settlement to period k's end)` (equals the street `w + k` for regular 30/360 and ACT/ACT-ICMA periods).
* Coupon of a period = outstanding balance x rate x year-fraction (so ACT/360 and ACT/365F coupons vary by period; stub coupons are pro-rated, ICMA stubs use the notional regular period).
* Accrued = outstanding balance x rate x yearfrac(period start, settlement). `clean = dirty - accrued`. Prices quoted per 100 of original face.
* Day counts: 30/360 US (NASD Feb rules), 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA.
* Business-day conventions: Unadjusted, Following, Modified Following, Preceding, Modified Preceding. Accrual uses unadjusted dates; curve discounting uses adjusted payment dates.
* Holiday calendar `IN-ILLUSTRATIVE` is a small fixed-date example, not an official list; load a real one via `Calendar(holidays=...)`.

## Layout

```
src/yubi_bond/  daycount calendars schedule termsheet cashflows pricing curve batch elasticity datagen benchmark cli
tests/          70 tests: unit, edge-case, seeded property/invariant tests (stdlib unittest; no extra deps)
SUBMISSION.md   write-up (<= 800 words)
```

## Known limitations

No long stubs, floating-rate or callable bonds, ex-coupon periods or settlement lags; yields are compounded at coupon
frequency only; elasticity demo data is synthetic (the model and calibration are real, the market observations are not).
