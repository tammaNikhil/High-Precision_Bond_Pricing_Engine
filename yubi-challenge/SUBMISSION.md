# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Tamma Nikhil Reddy<br>
**Institution & Roll Identifier:** VIT-AP | 23BCE7979<br>
**GitHub Repository Link:** https://github.com/tammaNikhil/High-Precision_Bond_Pricing_Engine<br>
**Target Commit Hash:** 2e8f5ac773c1275b06cdc3d69632fa67b3fd32a0

## 1. Problem Definition
Price fixed-income instruments deterministically from term sheets (frequency, day count, business-day rules, stubs, amortisation) and market data (yields, par curve): cash flows, accrued interest, clean/dirty price, yield, duration/convexity/DV01 and price elasticity of demand, at 100k+ bonds per run.

## 2. Solution Approach
1. User supplies term sheets (CSV/API) and a settlement date; `compile_batch` builds flat cash-flow arrays once.
2. Yields or a bootstrapped curve price every bond; prices invert to yields; risk is returned.
3. The elasticity module calibrates demand vs price, reporting ε and the revenue-maximising price.

Trade-offs: *compile once, reprice many* (term sheets are static, markets move); float64 hot path checked against a 60-digit `Decimal` reference rather than Decimal everywhere (speed vs exactness); NumPy over Numba/Rust (no native-build risk in the container); seeded sampled data, no lookup tables.

## 3. User Interface
CLI (`run`, `quote`) with machine-readable `out/results.json`.

## 4. System Architecture & Technical Approach
* Price: `P = Σ CF_k (1+y/f)^(−e_k)`, `e_k = f·Σ yearfrac`; `CF = B·c·yearfrac + principal`; accrued `= B·c·yearfrac(start, settle)`. Risk measures are analytic derivatives.
* Yield solve: bracketed Newton on `ln P(y)` (near-linear in y), bisection fallback, bracket [−50%, 500%].
* Curve: par-yield bootstrap, log-linear discount factors, z-spread by bisection.
* Elasticity: logit demand `Q = N/(1+e^{a+bP})`, closed-form OLS on log-odds, `ε = −bP(1−Q/N)`, revenue peak at ε = −1, yield elasticity `ε·(−D_mod·y)`.
* Data structures: frozen dataclasses; CSR layout with `np.add.reduceat` – O(total cash flows) memory, no padding.

## 5. Invariants, Concurrency & Edge Conditions
Tested (81 tests, seeded randomised properties): matches Microsoft's published Excel PRICE/YIELD examples (94.63436162) and an independent textbook PRICE over 600 random bonds; par bond = 100 on coupon dates; price strictly decreasing in yield; price↔yield round-trip < 1e-10; clean + accrued = dirty; accrued ≥ 0 and ≤ next coupon; analytic risk = Decimal finite differences; float vs Decimal < 1e-12; batch = scalar; bitwise-identical reruns on one machine (≤1 ulp across CPU architectures) and batch-order invariance; unsolvable, NaN/inf or yield-undefined targets flagged (NaN), never raised or contaminating neighbours; parallel compile bit-identical to serial; bootstrap reprices par instruments; ε(revenue-max) = −1.
Edge cases: leap day, EOM roll, holidays, Modified Following crossing, short stub, last cash flow, mid-life amortisation, negative/extreme/NaN yields, zero coupon, redemption ≠ 100, 15-day bond, matured/unissued, invalid inputs.

## 6. Empirical Benchmarks
Environment: macOS, Apple Silicon (arm64, 8 cores), Python 3.12.7, NumPy 2.5.4. Data: seeded synthetic 100,000 bonds (4.55M cash flows; all frequencies and day counts, zero-coupon and amortising bonds, tenors to 30y), settlement 2026-06-30.

| Operation | Result |
|---|---|
| Batch price | 2.32M bonds/s (0.043 s) |
| Batch risk (dur/convexity/DV01) | 842k bonds/s |
| Batch yield solve | 156k bonds/s (0.64 s) |
| Compile, serial | 7.1k bonds/s (14.0 s) |
| Compile, 8 workers | 24.5k bonds/s (4.1 s), 3.4× |
| Scalar price-only latency | p50 3.1 µs, p95 15.0 µs, p99 24.7 µs |
| Scalar yield solve | p50 27.5 µs, p99 290 µs |
| Max round-trip yield error | 2.6e-14 (3 unseen seeds: ≤ 1.8e-14) |
| Batch vs scalar / vs Decimal | 3.7e-16 / 1.4e-14 relative |

Full `make run`: 29 s. Elasticity: b̂ = 0.0813 vs 0.080.

## 7. Trade-Offs & Scalability
At 10× (1M bonds, 45M cash flows; tiled measurement on an x86 box): price 0.57 s, solve 9.5 s, arrays 1.1 GB. Compile is the bottleneck: ≈140 s serial, ≈41 s at the measured 3.4× parallel speed-up. Remediation: cache compiled batches by term-sheet hash, build only post-settlement periods, move compile to Rust/Numba, shard by bond to cap memory.
Limitations: no long stubs, floating/callable bonds or ex-coupon; illustrative holiday calendar; synthetic data.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) generated the code, tests and draft. I reviewed it and ran the 81 tests and benchmarks on my Mac.
Flaws found and fixed:
1. **Solver stall.** Newton on `P(y)` needed ~30 iterations for long, high-yield bonds, and after converging, noise-level residuals flipped the bracket so bisection pulled the iterate away (traced: converged at iteration 4, then drift). Fix: Newton on `ln P`, accept sub-tolerance steps; throughput 25k → 116k bonds/s.
2. **Wrong test oracles.** Generated tests expected ACT/ACT-ISDA = 1.0 for 2023-03-05→2024-03-05; hand calculation (302/365 + 64/366) showed the engine was right.
3. **Bad test setups:** an amortisation test ignored tranches repaid before settlement; an "unsolvable" 1e12 price was attainable; an oracle ignored the EOM rule.
4. **Real engine gap:** under 30/360 US, Dec-30→Dec-31 is zero days, so price is independent of yield and the solver returned an arbitrary yield. Found by an edge test; now raises/flags "yield undefined".
