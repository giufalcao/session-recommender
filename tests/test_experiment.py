import polars as pl
import pytest

from session_recommender.config import ExperimentConfig
from session_recommender.experiment import (
    EXPOSURES,
    Decision,
    Variant,
    analyze_experiment,
    assign_variant,
    check_split,
    required_sessions_per_variant,
)
from session_recommender.schema import ITEM_POPULARITY, LABELS, EventType

CONFIG = ExperimentConfig(
    name="test",
    treatment_share=0.5,
    sessions_per_variant=1000,
    max_p95_latency_ms=100,
    max_error_rate=0.01,
    max_popular_share_increase=0.05,
)
POPULARITY = pl.DataFrame(
    {"item_id": range(100), "item_clicks": range(100, 0, -1), "item_carts": 0, "item_orders": 0},
    schema=ITEM_POPULARITY,
)
POPULAR_ITEM, ORDERED_ITEM, OTHER_ITEM = 0, 50, 60


def exposures(
    variant: Variant,
    sessions: int,
    orders: int,
    latency_ms: float = 10,
    failures: int = 0,
    filler: int = OTHER_ITEM,
) -> pl.DataFrame:
    """The first `orders` sessions were recommended the item that every session ordered."""
    first_id = 0 if variant is Variant.CONTROL else 1_000_000
    return pl.DataFrame(
        [
            {
                "session_id": first_id + index,
                "variant": variant.value,
                "release": variant.value,
                "served_at": "2026-01-01T00:00:00+00:00",
                "latency_ms": latency_ms,
                "failed": index >= sessions - failures,
                "click_items": [filler],
                "cart_items": [filler],
                "order_items": [ORDERED_ITEM if index < orders else filler],
            }
            for index in range(sessions)
        ],
        schema=EXPOSURES,
    )


def analyze(control: pl.DataFrame, treatment: pl.DataFrame) -> tuple[Decision, list[str]]:
    seen = pl.concat([control, treatment])
    outcomes = pl.DataFrame(
        {
            "session_id": seen["session_id"].unique(),
            "event_type": EventType.ORDER.value,
            "relevant_items": [[ORDERED_ITEM]] * seen["session_id"].n_unique(),
        },
        schema=LABELS,
    )
    report = analyze_experiment(seen, outcomes, POPULARITY, CONFIG)
    return report.decision, report.broken_limits


CONTROL = exposures(Variant.CONTROL, 1000, orders=100)


@pytest.mark.parametrize(
    ("treatment", "expected"),
    [
        (exposures(Variant.TREATMENT, 1000, orders=200), (Decision.ADOPT, [])),
        (exposures(Variant.TREATMENT, 1000, orders=105), (Decision.KEEP_CONTROL, [])),
        (exposures(Variant.TREATMENT, 990, orders=200), (Decision.KEEP_RUNNING, [])),
        (exposures(Variant.TREATMENT, 500, orders=100), (Decision.INVALID, [])),
        (
            exposures(Variant.TREATMENT, 1000, orders=200, latency_ms=500),
            (Decision.KEEP_CONTROL, ["p95_latency_ms"]),
        ),
        (
            exposures(Variant.TREATMENT, 1000, orders=200, failures=50),
            (Decision.KEEP_CONTROL, ["error_rate"]),
        ),
        (
            exposures(Variant.TREATMENT, 1000, orders=200, filler=POPULAR_ITEM),
            (Decision.KEEP_CONTROL, ["popular_share"]),
        ),
    ],
    ids=["better", "same", "too early", "broken split", "slow", "errors", "only popular items"],
)
def test_decision(treatment: pl.DataFrame, expected: tuple[Decision, list[str]]) -> None:
    assert analyze(CONTROL, treatment) == expected


def test_a_session_counts_once() -> None:
    twice = pl.concat([CONTROL, CONTROL])
    treatment = exposures(Variant.TREATMENT, 1000, orders=200)
    assert analyze(twice, treatment) == (Decision.ADOPT, [])


def test_assignment_is_stable_and_follows_the_share() -> None:
    config = CONFIG.model_copy(update={"treatment_share": 0.2})
    variants = [assign_variant(session_id, config) for session_id in range(20_000)]
    assert variants == [assign_variant(session_id, config) for session_id in range(20_000)]
    treated = variants.count(Variant.TREATMENT)
    assert check_split(20_000 - treated, treated, 0.2) > 0.001


def test_another_experiment_shuffles_the_sessions() -> None:
    other = CONFIG.model_copy(update={"name": "other"})
    same = sum(assign_variant(i, CONFIG) == assign_variant(i, other) for i in range(10_000))
    assert 0.47 < same / 10_000 < 0.53


def test_sample_size_matches_the_textbook_value() -> None:
    # 10% to 12%, 95% confidence, 80% power: (1.96 + 0.8416)^2 * (0.09 + 0.1056) / 0.02^2
    assert required_sessions_per_variant(0.10, 0.20) == pytest.approx(3839, abs=2)
