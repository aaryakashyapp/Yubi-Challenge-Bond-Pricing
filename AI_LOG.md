# AI Assistance Audit Log

## Tools Used
- **Google Gemini**: code implementation, testing, verification, and documentation.
- **Claude**: prompt formulation and plan/report review.

## Logged Mistakes, Detection, and Fixes

1. **pytest 9.2.0 crash on Python 3.10.0 (`NodeId._str_cache`)**
   - **How found**: Running `.venv/bin/pytest -v` failed during `pytest_sessionstart` with `AttributeError: 'NodeId' object has no attribute '_str_cache'` in `_pytest/nodeid.py` (`@dataclass(frozen=True, slots=True, kw_only=True)` with `init=False` field under Python 3.10.0).
   - **Fix**: Downgraded and pinned `pytest==8.4.2` in `.venv` and `requirements-dev.lock`.

2. **`ACT/ACT_ICMA` reference-period coverage failure on business-day-adjusted schedules**
   - **Cause**: `generate_schedule` always adjusted `accrual_start`/`accrual_end` while storing unadjusted dates in `reference_periods`. When a holiday/weekend roll shifted `accrual_start` or `accrual_end` outside the unadjusted reference interval (e.g., `2026-01-30..2026-04-29` vs `2026-01-31..2026-04-30`), `_act_act_icma` rejected the interval as uncovered.
   - **How found**: QuantLib (`QuantLib 1.44`) schedule + `ActualActual.ISMA` cross-check on `2026-01-31..2026-07-31` (`MODIFIED_FOLLOWING`, holiday `2026-04-30`), where QuantLib returned `0.25` and our call raised `ValueError` (`covered 88 of 89 days`).
   - **Fix**: Added explicit `adjust_accrual: bool = False` in `generate_schedule`: default keeps `accrual_start`/`accrual_end` and `reference_periods` unadjusted (only `payment_date` is adjusted); when `adjust_accrual=True`, accrual dates and all quasi-coupon `reference_periods` boundaries are adjusted consistently from the same calendar/conventions so long-stub quasi-coupon periods remain contiguous with no gaps or overlaps. Also added an explicit contiguity assertion in `_act_act_icma`.

3. **GNU Make `docker` binary & credential helper `PATH` resolution**
   - **Cause**: `export PATH := $(PATH):/Applications/Docker.app/Contents/Resources/bin` in `Makefile` did not propagate into Make's recipe command resolution when `docker` was not symlinked in `/usr/local/bin`, causing `make: docker: No such file or directory`.
   - **How found**: Running `make test` failed on `docker build`.
   - **Fix**: Resolved `DOCKER := $(shell PATH="$(DOCKER_PATH)" command -v docker)` and passed `PATH="$(DOCKER_PATH)"` inline to recipe invocations.

4. **Test date setup in 31st-date remaining-fraction test**
   - **Cause**: `test_remaining_fraction_30_360_31st_and_month_end_never_negative` initially used `maturity_date=2026-07-30` with `issue_date=2026-01-29`, which placed a 1-day backward stub `(2026-01-29, 2026-01-30)` before `settlement=2026-01-31` (`2026-07-30 - 6M = 2026-01-30 > 2026-01-29`), landing settlement in period 1 instead of the intended 31st-date stub.
   - **How found**: `pytest` failed on `accrued_interest == 0.0` instead of `2/360 * 8`.
   - **Fix**: Updated test maturity date to `2026-07-25` so period 0 is `(2026-01-29, 2026-04-25)` and verified `tau_rem = 84/360 != yf(2026-01-31, 2026-04-25) = 85/360`.

5. **Finite-difference step size cancellation in convexity test**
   - **Cause**: `test_risk_amortizing_coupon_date_and_between_coupon_fd` used `h = 1e-6` for the second-order central difference `(P(y+h) - 2P(y) + P(y-h)) / h^2`, losing ~12 digits of float64 precision (`ulp(100) / 1e-12`) and introducing `~2.9e-4` numerical noise.
   - **How found**: `pytest` failed on `1.1068455... != 1.1071388...` at negative yield `-0.015`.
   - **Fix**: Used `h = 1e-4` (`~eps^(1/4)`) for the second-order convexity difference while tightening the assertion to `rel=1e-6, abs=1e-6`.

6. **Hypothesis 6.168.5 `TreeNode` crash in local Python 3.10.0 `.venv`**
   - **Cause**: Similar to `pytest 9.2.0`, `hypothesis 6.168.5` uses `@dataclass(slots=True)` on `TreeNode` triggering Python 3.10.0's `dataclasses` slot-initialization bug (`AttributeError: 'TreeNode' object has no attribute 'is_exhausted'`).
   - **How found**: Running `.venv/bin/pytest` failed on all 3 Hypothesis tests in `tests/test_invariants.py`, whereas Docker `make test` (`Python 3.12.16`) passed 67/67.
   - **Fix**: Logged environment constraint (Docker target uses `Python 3.12.16`; local `.venv` non-Hypothesis tests run on Python 3.10.0, full suite verified via `make test` in Docker).
