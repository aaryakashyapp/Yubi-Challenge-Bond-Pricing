"""Fixed-coupon, zero-coupon, and amortizing bond specifications and cash flows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Sequence

from bondengine.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    add_months,
    is_end_of_month,
    parse_business_day_convention,
)
from bondengine.daycount import DayCountConvention, parse_day_count, year_fraction
from bondengine.schedule import StubType, generate_schedule, parse_stub_type


class BondType(str, Enum):
    """Supported bond structures."""

    FIXED = "FIXED"
    ZERO = "ZERO"
    AMORTIZING = "AMORTIZING"


_BOND_TYPE_ALIASES: dict[str, BondType] = {b.value: b for b in BondType}
_VALID_FREQUENCIES = frozenset({1, 2, 4, 12})


def parse_bond_type(value: BondType | str) -> BondType:
    """Normalize a bond type enum or string."""
    if isinstance(value, BondType):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid bond type: {type(value).__name__}")
    key = value.strip().upper()
    if key not in _BOND_TYPE_ALIASES:
        raise ValueError(f"Unsupported bond type: {value!r}")
    return _BOND_TYPE_ALIASES[key]


@dataclass(frozen=True)
class BondSpec:
    """Contractual specification of a fixed, zero-coupon, or amortizing bond."""

    bond_id: str
    bond_type: BondType
    issue_date: date
    maturity_date: date
    notional: float = 100.0
    coupon_rate: float = 0.0
    frequency: int = 2
    day_count: DayCountConvention = DayCountConvention.THIRTY_360
    business_day_conv: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    termination_day_conv: BusinessDayConvention | None = None
    stub_type: StubType = StubType.SHORT_FIRST
    end_of_month: bool = False
    adjust_accrual: bool = False
    amortization_schedule: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.bond_id or not isinstance(self.bond_id, str):
            raise ValueError("bond_id must be a non-empty string")
        object.__setattr__(self, "bond_type", parse_bond_type(self.bond_type))
        if isinstance(self.issue_date, datetime) or not isinstance(self.issue_date, date):
            raise TypeError(f"issue_date must be datetime.date, got {type(self.issue_date).__name__}")
        if isinstance(self.maturity_date, datetime) or not isinstance(self.maturity_date, date):
            raise TypeError(
                f"maturity_date must be datetime.date, got {type(self.maturity_date).__name__}"
            )
        if self.issue_date >= self.maturity_date:
            raise ValueError(
                f"issue_date ({self.issue_date}) must be < maturity_date ({self.maturity_date})"
            )
        if not isinstance(self.notional, (int, float)) or self.notional <= 0.0:
            raise ValueError(f"notional must be > 0, got {self.notional}")
        object.__setattr__(self, "notional", float(self.notional))

        if not isinstance(self.coupon_rate, (int, float)) or self.coupon_rate < 0.0:
            raise ValueError(f"coupon_rate must be >= 0, got {self.coupon_rate}")
        object.__setattr__(self, "coupon_rate", float(self.coupon_rate))

        if self.frequency not in _VALID_FREQUENCIES:
            raise ValueError(
                f"frequency must be one of {sorted(_VALID_FREQUENCIES)}, got {self.frequency}"
            )
        object.__setattr__(self, "day_count", parse_day_count(self.day_count))
        object.__setattr__(
            self, "business_day_conv", parse_business_day_convention(self.business_day_conv)
        )
        if self.termination_day_conv is not None:
            object.__setattr__(
                self,
                "termination_day_conv",
                parse_business_day_convention(self.termination_day_conv),
            )
        object.__setattr__(self, "stub_type", parse_stub_type(self.stub_type))

        if self.bond_type == BondType.ZERO:
            if self.coupon_rate != 0.0:
                raise ValueError(f"ZERO bond must have coupon_rate=0.0, got {self.coupon_rate}")
            if self.amortization_schedule is not None:
                raise ValueError("ZERO bond cannot specify an amortization_schedule")
        elif self.bond_type == BondType.FIXED:
            if self.amortization_schedule is not None:
                raise ValueError("FIXED bond cannot specify an amortization_schedule")
        elif self.bond_type == BondType.AMORTIZING:
            if self.amortization_schedule is None or len(self.amortization_schedule) == 0:
                raise ValueError("AMORTIZING bond requires a non-empty amortization_schedule")
            factors = tuple(float(x) for x in self.amortization_schedule)
            if any(x < 0.0 for x in factors):
                raise ValueError("amortization_schedule entries must be >= 0")
            total = sum(factors)
            if abs(total - 1.0) > 1e-9:
                raise ValueError(
                    f"amortization_schedule must sum to 1.0, got {total:.12f}"
                )
            object.__setattr__(self, "amortization_schedule", factors)


@dataclass(frozen=True)
class CashFlow:
    """Single bond cash-flow period with accrual, notional, coupon, and principal details."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    reference_periods: tuple[tuple[date, date], ...]
    accrual_factor: float
    outstanding_notional: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    is_stub: bool


def generate_quasi_coupon_periods(
    start: date,
    maturity: date,
    frequency: int,
    *,
    end_of_month: bool = False,
) -> tuple[tuple[date, date], ...]:
    """Build contiguous quasi-coupon reference periods stepping back from maturity."""
    if start >= maturity:
        raise ValueError(f"start ({start}) must be < maturity ({maturity})")
    if frequency not in _VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {sorted(_VALID_FREQUENCIES)}, got {frequency}")
    step_months = 12 // frequency
    preserve_eom = end_of_month and is_end_of_month(maturity)

    boundaries: list[date] = [maturity]
    k = 1
    while True:
        prev_d = add_months(maturity, -k * step_months, preserve_eom=preserve_eom)
        boundaries.append(prev_d)
        if prev_d <= start:
            break
        k += 1
    boundaries.reverse()
    return tuple((boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1))


def build_cashflows(
    bond: BondSpec,
    calendar: HolidayCalendar | None = None,
) -> tuple[CashFlow, ...]:
    """Generate the ordered contractual CashFlow schedule for a bond."""
    cal = calendar if calendar is not None else HolidayCalendar()

    if bond.bond_type == BondType.ZERO:
        term_bdc = (
            bond.termination_day_conv
            if bond.termination_day_conv is not None
            else bond.business_day_conv
        )
        pay_date = cal.adjust(bond.maturity_date, term_bdc)
        acc_end = pay_date if bond.adjust_accrual else bond.maturity_date
        acc_start = cal.adjust(bond.issue_date, bond.business_day_conv) if bond.adjust_accrual else bond.issue_date
        if acc_start >= acc_end:
            raise ValueError(f"Zero-coupon accrual period inverted: {acc_start} >= {acc_end}")
        refs = generate_quasi_coupon_periods(
            acc_start, acc_end, bond.frequency, end_of_month=bond.end_of_month
        )
        alpha = year_fraction(
            acc_start,
            acc_end,
            bond.day_count,
            freq=bond.frequency,
            ref_periods=refs,
        )
        return (
            CashFlow(
                period_index=0,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                reference_periods=refs,
                accrual_factor=alpha,
                outstanding_notional=bond.notional,
                coupon_amount=0.0,
                principal_amount=bond.notional,
                total_amount=bond.notional,
                is_stub=False,
            ),
        )

    schedule = generate_schedule(
        effective_date=bond.issue_date,
        termination_date=bond.maturity_date,
        frequency=bond.frequency,
        calendar=cal,
        business_day_conv=bond.business_day_conv,
        termination_day_conv=bond.termination_day_conv,
        stub_type=bond.stub_type,
        end_of_month=bond.end_of_month,
        adjust_accrual=bond.adjust_accrual,
    )
    n_periods = len(schedule)

    if bond.bond_type == BondType.FIXED:
        principal_fractions: Sequence[float] = tuple(
            1.0 if idx == n_periods - 1 else 0.0 for idx in range(n_periods)
        )
    else:
        assert bond.amortization_schedule is not None
        if len(bond.amortization_schedule) != n_periods:
            raise ValueError(
                f"amortization_schedule length ({len(bond.amortization_schedule)}) "
                f"must match schedule periods ({n_periods})"
            )
        principal_fractions = bond.amortization_schedule

    cashflows: list[CashFlow] = []
    remaining_fraction = 1.0
    for idx, period in enumerate(schedule):
        alpha = year_fraction(
            period.accrual_start,
            period.accrual_end,
            bond.day_count,
            freq=bond.frequency,
            ref_periods=period.reference_periods,
        )
        outstanding = bond.notional * remaining_fraction
        coupon = outstanding * bond.coupon_rate * alpha
        principal = bond.notional * principal_fractions[idx]
        cashflows.append(
            CashFlow(
                period_index=idx,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                payment_date=period.payment_date,
                reference_periods=period.reference_periods,
                accrual_factor=alpha,
                outstanding_notional=outstanding,
                coupon_amount=coupon,
                principal_amount=principal,
                total_amount=coupon + principal,
                is_stub=period.is_stub,
            )
        )
        remaining_fraction = max(0.0, remaining_fraction - principal_fractions[idx])

    return tuple(cashflows)
