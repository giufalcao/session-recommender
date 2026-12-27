"""A/B test: who sees which version, and the analysis with a rule written before the result."""

import hashlib
import math
from enum import StrEnum

import polars as pl

from session_recommender.config import ExperimentConfig, StrictModel
from session_recommender.schema import ITEM_LIST, EventType

EXPOSURES = pl.Schema(
    [
        ("session_id", pl.Int64),
        ("variant", pl.String),
        ("release", pl.String),
        ("served_at", pl.String),
        ("latency_ms", pl.Float64),
        ("failed", pl.Boolean),
        ("click_items", ITEM_LIST),
        ("cart_items", ITEM_LIST),
        ("order_items", ITEM_LIST),
    ]
)
MIN_SPLIT_P_VALUE = 0.001
Z_95 = 1.959964
Z_POWER_80 = 0.841621
POPULAR_FRACTION = 0.01


class Variant(StrEnum):
    CONTROL = "control"
    TREATMENT = "treatment"


class Decision(StrEnum):
    ADOPT = "adopt"
    KEEP_CONTROL = "keep_control"
    KEEP_RUNNING = "keep_running"  # not enough sessions yet: no result is shown as final
    INVALID = "invalid"  # the split is not the planned one, so the comparison means nothing


class VariantSummary(StrictModel):
    sessions: int
    conversion_rate: float  # sessions that ordered an item they were recommended
    p95_latency_ms: float
    error_rate: float
    popular_share: float  # recommendations that go to the most popular items


class ExperimentReport(StrictModel):
    control: VariantSummary
    treatment: VariantSummary
    split_p_value: float
    difference: float
    ci_low: float
    ci_high: float
    broken_limits: list[str]
    decision: Decision


def assign_variant(session_id: int, experiment: ExperimentConfig) -> Variant:
    """The same session always gets the same variant. Another experiment shuffles them again."""
    digest = hashlib.sha256(f"{experiment.name}:{session_id}".encode()).digest()
    position = int.from_bytes(digest[:8]) / 2**64
    return Variant.TREATMENT if position < experiment.treatment_share else Variant.CONTROL


def required_sessions_per_variant(control_rate: float, relative_gain: float) -> int:
    """Sessions needed to see the gain with 95% confidence and 80% power."""
    treatment_rate = control_rate * (1 + relative_gain)
    if not 0 < control_rate < 1 or not 0 < treatment_rate < 1 or relative_gain == 0:
        raise ValueError("rates must be between 0 and 1, and the gain cannot be zero")
    variance = control_rate * (1 - control_rate) + treatment_rate * (1 - treatment_rate)
    return math.ceil((Z_95 + Z_POWER_80) ** 2 * variance / (treatment_rate - control_rate) ** 2)


def analyze_experiment(
    exposures: pl.DataFrame, outcomes: pl.DataFrame, item_popularity: pl.DataFrame, config: ExperimentConfig
) -> ExperimentReport:
    """Compare the variants. `outcomes` has the items each session ordered, in the LABELS format."""
    popular_items = _most_popular_items(item_popularity)
    control, treatment = (
        _summarize(exposures.filter(pl.col("variant") == variant), outcomes, popular_items)
        for variant in Variant
    )
    split_p_value = check_split(control.sessions, treatment.sessions, config.treatment_share)
    difference = treatment.conversion_rate - control.conversion_rate
    margin = Z_95 * math.sqrt(_rate_variance(control) + _rate_variance(treatment))
    broken_limits = _find_broken_limits(control, treatment, config)

    if split_p_value < MIN_SPLIT_P_VALUE:
        decision = Decision.INVALID
    elif broken_limits:
        decision = Decision.KEEP_CONTROL
    elif min(control.sessions, treatment.sessions) < config.sessions_per_variant:
        decision = Decision.KEEP_RUNNING
    else:
        decision = Decision.ADOPT if difference - margin > 0 else Decision.KEEP_CONTROL
    return ExperimentReport(
        control=control,
        treatment=treatment,
        split_p_value=split_p_value,
        difference=difference,
        ci_low=difference - margin,
        ci_high=difference + margin,
        broken_limits=broken_limits,
        decision=decision,
    )


def check_split(control_sessions: int, treatment_sessions: int, treatment_share: float) -> float:
    """Chi-square p-value of the split. Very low means the assignment or the logging is broken."""
    total = control_sessions + treatment_sessions
    expected_treatment = total * treatment_share
    expected_control = total - expected_treatment
    deviation = (treatment_sessions - expected_treatment) ** 2
    return math.erfc(math.sqrt(deviation * (1 / expected_treatment + 1 / expected_control) / 2))


def _summarize(exposures: pl.DataFrame, outcomes: pl.DataFrame, popular_items: pl.Series) -> VariantSummary:
    if exposures.is_empty():
        raise ValueError("a variant has no exposures")
    ordered = outcomes.filter(pl.col("event_type") == EventType.ORDER).select(
        pl.col("session_id").cast(pl.Int64), ordered_items="relevant_items"
    )
    converted = (
        exposures.join(ordered, on="session_id", how="left")
        .with_columns(
            hit=(pl.col("order_items").list.set_intersection("ordered_items").list.len() > 0).fill_null(False)
        )
        .group_by("session_id")
        .agg(pl.col("hit").any())
    )
    served = exposures.filter(~pl.col("failed"))
    recommended = served.select(item_id=pl.concat_list("click_items", "cart_items", "order_items").explode())
    return VariantSummary(
        sessions=converted.height,
        conversion_rate=float(converted.select(pl.col("hit").mean()).item()),
        p95_latency_ms=float(served.select(pl.col("latency_ms").quantile(0.95)).item() or 0),
        error_rate=float(exposures.select(pl.col("failed").mean()).item()),
        popular_share=float(
            recommended.select(pl.col("item_id").is_in(popular_items.implode()).mean()).item() or 0
        ),
    )


def _most_popular_items(item_popularity: pl.DataFrame) -> pl.Series:
    events = pl.sum_horizontal("item_clicks", "item_carts", "item_orders")
    ranked = item_popularity.with_columns(events=events).sort(["events", "item_id"], descending=[True, False])
    return ranked["item_id"].head(max(1, round(item_popularity.height * POPULAR_FRACTION)))


def _rate_variance(summary: VariantSummary) -> float:
    return summary.conversion_rate * (1 - summary.conversion_rate) / summary.sessions


def _find_broken_limits(
    control: VariantSummary, treatment: VariantSummary, config: ExperimentConfig
) -> list[str]:
    limits = {
        "p95_latency_ms": treatment.p95_latency_ms > config.max_p95_latency_ms,
        "error_rate": treatment.error_rate > config.max_error_rate,
        "popular_share": treatment.popular_share - control.popular_share > config.max_popular_share_increase,
    }
    return [name for name, is_broken in limits.items() if is_broken]
