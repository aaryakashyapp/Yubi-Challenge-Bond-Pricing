# High-Precision Bond Pricing Engine

Deterministic, high-throughput bond pricing, curve bootstrapping, risk analytics, and demand elasticity engine.

## Run Commands

Run the engine end-to-end on `data/sample/` (builds and executes inside a digest-pinned `python:3.12-slim` container in ~11s, well under the 3-minute limit) with one command:

```bash
make run
```

Additional `make` targets:

- `make run DATA_DIR=/abs/or/rel/path` — mount an external unseen dataset read-only and run CLI on it
- `make test` — build `test` stage (with pinned `pytest`, `hypothesis`, `QuantLib`) and run full test suite
- `make bench` — run reproducible performance benchmarks inside the runtime container (`aarch64` native)
- `make local-run` — run locally with `PYTHONPATH=src python3 -m bondengine.cli`

Plain Docker equivalent (no `make` required):

```bash
# Equivalent single command to build and run on data/sample/
docker build --target runtime -t bondengine:runtime . && docker run --rm bondengine:runtime

# Mount an external dataset directory read-only
docker run --rm -v "/path/to/data:/input:ro" bondengine:runtime python -m bondengine.cli --data-dir /input

# Build and run the full test suite
docker build --target test -t bondengine:test . && docker run --rm bondengine:test
```

## Execution Flow

`input files (holidays.json, curve_quotes.csv, bonds.csv, demand.csv)` -> `validation (io.py)` -> `calendars, schedules & day counts (calendar.py, schedule.py, daycount.py)` -> `cashflows & curve bootstrap (cashflows.py, curve.py)` -> `pricing, yield solver & risk (pricing.py, risk.py)` -> `demand elasticity (elasticity.py)` -> `JSON output (cli.py)`.

## Input Schemas (`DATA_DIR`)

Every dataset directory must contain four files:

1. `holidays.json`:
   ```json
   {"calendar_name": "SAMPLE_CAL", "holidays": ["2026-01-01", "2026-12-25"]}
   ```
2. `curve_quotes.csv`:
   `instrument_id,instrument_type,settlement_date,maturity_date,rate,frequency,day_count,business_day_conv,clean_price`
   - `instrument_type`: `DEPOSIT` (simple money-market rate, `clean_price` blank) or `PAR_BOND` / `BOND` (coupon in `rate`, market clean price per 100 in `clean_price`).
3. `bonds.csv`:
   `bond_id,bond_type,issue_date,maturity_date,settlement_date,notional,coupon_rate,frequency,day_count,business_day_conv,stub_type,end_of_month,yield_input,amortization_schedule`
   - `bond_type`: `FIXED`, `ZERO` (`coupon_rate=0.0`, default semi-annual `frequency=2`), or `AMORTIZING` (`;` separated principal fractions summing to `1.0`).
   - `day_count`: `30/360`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ICMA`.
   - `business_day_conv`: `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`.
   - `stub_type`: `SHORT_FIRST`, `LONG_FIRST`, `SHORT_LAST`, `LONG_LAST`.
4. `demand.csv`:
   `observation_id,price,quantity` (strictly positive finite floats).

Invalid inputs report `<file> row <N> field '<name>': <reason>` to `stderr` and exit non-zero.

## Conventions

- **30/360 (Bond Basis)**: if `D1 == 31`, set `D1 = 30`; if `D2 == 31` and `D1 == 30`, set `D2 = 30`; no February EOM adjustment. **30E/360**: any `31` becomes `30`.
- **Act/Act ICMA**: splits long stubs across contiguous quasi-coupon reference periods per ICMA Rule 251.
- **Schedules**: `adjust_accrual=False` by default (accrual and reference periods stay unadjusted; only `payment_date` is business-day adjusted). Setting `adjust_accrual=True` adjusts accrual and quasi-coupon reference boundaries consistently.
- **Pricing & Amortizing**: Remaining fraction in the settlement period is `alpha_i0 - year_fraction(period_start, settlement)`. Per-100 `clean_price`, `dirty_price`, and `accrued_interest` are quoted per 100 of **current outstanding principal**; currency PV amounts are exposed separately.
- **Curve**: Anchored at quote `settlement_date` (`t=0, DF=1`), time axis `ACT/365F`, simple deposit compounding, `short_end=FLAT_ZERO`, `extrapolation=RAISE` by default (explicit `FLAT_ZERO` / `FLAT_FORWARD` opt-in). Negative rates allowed whenever `DF > 0`.
- **Risk**: Macaulay time is `u / frequency`; `DV01 = Modified_Duration * Dirty * 1e-4` (positive when price falls on +1 bp).

## Known Limitations

- **Accrual-date discounting**: Yield exponents `u_i` and curve lookup dates use `accrual_end`; adjusted `payment_date` shifts the cash payment calendar date without shifting the discount factor date.
- **Par-bond invariant scope**: Under `ACT/360` and `ACT/365F`—and under `30/360` (no Feb adjustment) or `30E/360` on February month-end EOM schedules—`frequency * alpha_i != 1.0`, so `coupon_rate == yield` on a coupon date does not price at `100.0` (e.g., `99.999069` under `30/360` and `99.999765` under `30E/360` on `2024-02-29..2026-08-31` EOM at 6%). Par=100 holds when `frequency * alpha_i == 1.0` across all remaining periods (regular `ACT/ACT_ICMA`, and regular non-Feb-EOM `30/360` or `30E/360`).
- **Yield solver vectorization**: `yield_batch_from_price` invokes scalar safeguarded Newton-bisection per bond (not vectorized across bonds).
- **QuantLib adjusted `LONG_FIRST` difference**: With `adjust_accrual=True` on `LONG_FIRST` (`2026-01-17..2027-03-15`, `FOLLOWING`), schedule dates match `QuantLib 1.44`, while `Act/Act ICMA` differs on the broken quasi-coupon period (`56/364 + 0.5` ours vs `56/362 + 0.5` QuantLib) because our engine steps from the unadjusted anchor grid (`2025-09-15 -> 2026-03-16`, 182d) whereas QuantLib `ActualActual.ISMA` subtracts 6M from the adjusted boundary `2026-03-16` (`2025-09-16`, 181d). In the default unadjusted mode (`adjust_accrual=False`), both match `59/362 + 0.5` to `1e-12`.
