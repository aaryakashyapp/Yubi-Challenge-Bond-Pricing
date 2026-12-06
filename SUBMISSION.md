**Submission Header:** Problem 1 - High-Precision Bond Pricing Engine
**Candidate Name:** Aarya Kashyap
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11106
**GitHub Repository Link:** https://github.com/aaryakashyapp/Yubi-Challenge-Bond-Pricing.git
**Target Commit Hash:** `14b4013565e4173a0c8da0af25550d5809a81d28`

## 1. Problem Definition
Fixed-income valuation requires deterministic calendars, stubs, day counts, curve bootstrapping, risk, demand elasticity, and batch pricing. Silent approximations in month-end rules, accrued interest, or extrapolation corrupt prices and hedges.

## 2. Solution Approach with Use Case
**Workflow:**
1. Place `holidays.json`, `curve_quotes.csv`, `bonds.csv`, and `demand.csv` in a directory.
2. Run `make run DATA_DIR=/path` (or `make run` on sample data; Docker alternatives in `README.md`).
3. CLI validates schemas, bootstraps the curve, prices bonds at yield and off-curve, computes risk and elasticity, and outputs JSON.

**Trade-offs:** Pure Python + NumPy `2.2.6` at runtime (QuantLib test-only) keeps the image minimal (`10.79s` `--no-cache` build+run) and preserves Bond Basis `30/360` and ICMA stubs.

## 3. User Interface Design
`python -m bondengine.cli --data-dir <dir> [--interpolation LOG_LINEAR_DF|LINEAR_ZERO] [--extrapolation RAISE|FLAT_FORWARD|FLAT_ZERO]`. Bad rows raise `InputValidationError` printing `<file> row <N> field '<name>': <reason>` to `stderr` and exit `1`.

## 4. System Architecture & Technical Approach
`src/bondengine/` has ten modules: `daycount`, `calendar`, `schedule`, `cashflows`, `curve`, `pricing`, `risk`, `elasticity`, `io`, `cli`.
- **Day counts & schedules:** `30/360` (Bond Basis, no Feb adjustment), `30E/360`, `ACT/360`, `ACT/365F`, and `ACT/ACT_ICMA` (contiguous quasi-coupon periods for long stubs). `adjust_accrual=False` keeps accrual/reference periods unadjusted while adjusting `payment_date`; `adjust_accrual=True` adjusts both consistently.
- **Pricing & solver:** For settlement `t_s` in period `i_0`, `tau_rem = alpha_i0 - yf(s_i0, t_s)`. Exponents `u_i0 = f * tau_rem` and `u_i = u_{i-1} + f * alpha_i` discount via `(1 + y/f)^(-u_i)`. Amortizing bonds quote clean/dirty/accrued per 100 of current principal alongside currency PVs. `yield_from_price` uses safeguarded Newton-Raphson with bisection fallback and `log1p`/`y_min_safe` bounds.
- **Curve, risk & elasticity:** `bootstrap_curve` solves nodes `DF_k > 0` against dirty price, allowing negative rates. Risk computes Macaulay duration (`u/f`), convexity, and positive `DV01 = D_Mod * Dirty * 1e-4`. Elasticity reports log-log OLS, arc elasticity, `R^2`, RMSE, count, and noisy/upward-sloping warnings.

## 5. Invariants, Concurrency & Edge Conditions
All 68 tests pass in Docker (`Python 3.12.16`: `1.54s`–`1.59s` `aarch64`, `25.49s` `amd64`), covering Hypothesis properties, finite-difference risk, 10k-bond stress, and QuantLib 1.44 cross-checks (`1e-10`–`1e-12`):
- **Invariants:** Par=100 when `f * alpha_i = 1` (regular `ACT/ACT_ICMA`, non-Feb-EOM `30/360`/`30E/360`), monotonic price/yield, round-trip `< 1e-9`, `dirty = clean + accrued`, curve repricing, batch/scalar parity (`1e-10`), and out-of-range rejection (`extrapolation=RAISE`).
- **Edge cases & limits:** Covers stubs, 31st/Feb-EOM dates, amortizing steps, and negative rates. Deterministic on tested platforms; thread safety untested. Limits: accrual-date discounting; `ACT/360`, `ACT/365F`, and Feb-EOM `30/360`/`30E/360` par schedules deviate slightly from 100; under `adjust_accrual=True` `LONG_FIRST`, QuantLib `ActualActual.ISMA` differs on the broken quasi-coupon.

## 6. Empirical Benchmarks & Performance Metrics
Measured in `aarch64` Docker (`Python 3.12.16`, `NumPy 2.2.6`, 10 CPUs, unbounded RAM/CPU) via `make bench` on 2–10y Fixed/Zero/Amortizing portfolios (`M=40`). Cold batch is `0.83x`–`0.95x` vs scalar because schedule packing takes `98.8%`–`99.8%`; pre-packed array repricing achieves `2.90x`–`4.20x` speedup:

| N | Cold Batch p50/p99 | Cold Scalar p50/p99 | Prepacked Array p50/p99 | Prepacked Scalar p50 | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1k | 38.1/40.8ms | 36.3/36.6ms | 0.28/0.35ms (3.52M/s) | 0.82ms (1.22M/s) | 2.90x |
| 10k | 414.9/419.3ms | 365.3/366.9ms | 2.04/3.33ms (4.91M/s) | 8.56ms (1.17M/s) | 4.20x |
| 50k | 2217/2267ms | 1844/1850ms | 12.1/22.2ms (4.12M/s) | 46.0ms (1.09M/s) | 3.79x |

Pre-packed price+risk hits `1.81M/s` (`5.51ms` at 10k); `yield_batch_from_price` is scalar-looped (`23.7k/s`, `422.29ms` p50 at 10k).

## 7. Trade-Off Analysis & Scalability Limits
Pure-Python `datetime.date` schedules favor auditability and convention accuracy over cold-start speed. At `10x` scale (500k bonds), Python schedule packing (`0.83x` cold batch) and scalar yield solving bottleneck. **Remediation:** cache `BatchScheduleMatrix` across scenario shocks, vectorize date grids via NumPy `datetime64[D]`, and vectorize Newton-bisection with active masks.

## 8. AI Assistance Audit Log
- **Tools:** Google Gemini for implementation, tests, and docs; Claude for prompts and review (full log: `AI_LOG.md`).
- **Flaw & fix (`AI_LOG.md` #2):** `generate_schedule` initially adjusted `accrual_start`/`accrual_end` while leaving `reference_periods` unadjusted. QuantLib 1.44 raised `ValueError` (`covered 88 of 89 days`) when holiday rolls shifted accrual bounds outside unadjusted reference bounds. **Fix:** added `adjust_accrual=False` default (adjusting only `payment_date`), synchronized reference adjustment when `adjust_accrual=True`, and added a contiguity check in `_act_act_icma`.
