"""Offline score and the decision rule: a version is approved only if its gain is clearly above zero."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from session_recommender.schema import LIST_LENGTH, EventType

LABEL_KEY = ["session_id", "event_type"]
METRIC_WEIGHT = {EventType.CLICK: 0.10, EventType.CART: 0.30, EventType.ORDER: 0.60}
BOOTSTRAP_RESAMPLES = 200
BOOTSTRAP_SEED = 123


@dataclass(frozen=True)
class GainEstimate:
    gain: float
    ci_low: float
    ci_high: float

    @property
    def is_positive(self) -> bool:
        return self.ci_low > 0


def count_hits(recommendations: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Per label: how many relevant items were in the list, and how many could have been."""
    hits = pl.col("recommended_items").list.set_intersection("relevant_items").list.len()
    return (
        labels.join(recommendations, on=LABEL_KEY, how="left")
        .select(
            *LABEL_KEY,
            hits=hits.fill_null(0),
            possible_hits=pl.col("relevant_items").list.len().clip(upper_bound=LIST_LENGTH),
        )
        .sort(LABEL_KEY)
    )


def recall_by_event_type(hits: pl.DataFrame) -> dict[EventType, float]:
    recalls = _recalls(hits, np.ones(hits.height))
    return {event_type: float(recalls[event_type]) for event_type in EventType}


def weighted_recall(hits: pl.DataFrame) -> float:
    return _weighted_recall(hits, np.ones(hits.height))


def paired_bootstrap(
    candidate: pl.DataFrame,
    reference: pl.DataFrame,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> GainEstimate:
    """95% interval of the gain, resampling sessions. Both versions see the same resample."""
    if not candidate.select(LABEL_KEY).equals(reference.select(LABEL_KEY)):
        raise ValueError("the two versions were not scored on the same labels")
    session = candidate["session_id"].rank("dense").to_numpy().astype(np.int64) - 1
    random = np.random.default_rng(seed)
    gains = []
    for _ in range(resamples):
        weights = random.poisson(1.0, int(session.max()) + 1).astype(np.float64)[session]
        gains.append(_weighted_recall(candidate, weights) - _weighted_recall(reference, weights))
    ci_low, ci_high = np.percentile(gains, [2.5, 97.5])
    return GainEstimate(
        gain=weighted_recall(candidate) - weighted_recall(reference),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
    )


def _recalls(hits: pl.DataFrame, weights: np.ndarray) -> np.ndarray:
    event_type = hits["event_type"].to_numpy()
    found = np.bincount(event_type, weights=weights * hits["hits"].to_numpy(), minlength=len(EventType))
    possible = np.bincount(
        event_type, weights=weights * hits["possible_hits"].to_numpy(), minlength=len(EventType)
    )
    recalls: np.ndarray = found / np.maximum(possible, 1e-12)
    return recalls


def _weighted_recall(hits: pl.DataFrame, weights: np.ndarray) -> float:
    recalls = _recalls(hits, weights)
    return float(sum(METRIC_WEIGHT[event_type] * recalls[event_type] for event_type in EventType))
