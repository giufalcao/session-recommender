"""Everything a recommender version needs to answer, built from events. No files here."""

from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from session_recommender.config import RecommenderConfig
from session_recommender.covisitation import Matrices, build_matrices
from session_recommender.ranker import RankerModels
from session_recommender.schema import ITEM_POPULARITY, EventType, validate_table

POPULAR_ITEMS = 100


@dataclass(frozen=True)
class Artifacts:
    config: RecommenderConfig
    matrices: Matrices
    item_popularity: pl.DataFrame
    popular_clicks: list[int]
    popular_orders: list[int]
    ranker_models: RankerModels | None = None


def build_artifacts(
    events: pl.DataFrame, recent_events: pl.DataFrame, config: RecommenderConfig
) -> Artifacts:
    """Matrices come from all the events; popularity comes only from the recent ones."""
    item_popularity = count_item_events(recent_events)
    return Artifacts(
        config=config,
        matrices=build_matrices(
            events, config.matrices, min_neighbors=config.ranker.neighbors_per_item if config.ranker else 0
        ),
        item_popularity=item_popularity,
        popular_clicks=_most_popular(item_popularity, "item_clicks"),
        popular_orders=_most_popular(item_popularity, "item_orders"),
    )


def count_item_events(events: pl.DataFrame) -> pl.DataFrame:
    counts = events.group_by("item_id").agg(
        item_clicks=(pl.col("event_type") == EventType.CLICK).sum(),
        item_carts=(pl.col("event_type") == EventType.CART).sum(),
        item_orders=(pl.col("event_type") == EventType.ORDER).sum(),
    )
    return validate_table(counts.sort("item_id"), ITEM_POPULARITY, "item popularity")


class ArtifactsLookup:
    """Cuts the artifacts down to the rows one session needs, so the API runs the same code as the batch."""

    def __init__(self, artifacts: Artifacts) -> None:
        self._artifacts = artifacts
        self._matrix_keys = {
            name: table["item_id"].to_numpy() for name, table in artifacts.matrices.tables().items()
        }
        self._popularity_keys = artifacts.item_popularity["item_id"].to_numpy()

    def select(self, item_ids: list[int]) -> Artifacts:
        seen = np.unique(np.asarray(item_ids, dtype=np.int32))
        matrices = self._artifacts.matrices.transform(
            lambda name, table: _select_rows(table, self._matrix_keys[name], seen)
        )
        if self._artifacts.ranker_models is None:
            return replace(self._artifacts, matrices=matrices)
        neighbors = [table["neighbor_id"].to_numpy() for table in matrices.tables().values()]
        candidates = np.unique(np.concatenate([seen, *neighbors]))
        popularity = _select_rows(self._artifacts.item_popularity, self._popularity_keys, candidates)
        return replace(self._artifacts, matrices=matrices, item_popularity=popularity)


def _select_rows(table: pl.DataFrame, sorted_keys: np.ndarray, wanted: np.ndarray) -> pl.DataFrame:
    """Rows whose key is wanted, by binary search. The table must be sorted by the key."""
    starts = np.searchsorted(sorted_keys, wanted, side="left")
    ends = np.searchsorted(sorted_keys, wanted, side="right")
    rows = [np.arange(start, end) for start, end in zip(starts, ends, strict=True)]
    return table[np.concatenate(rows)] if rows else table.clear()


def _most_popular(item_popularity: pl.DataFrame, count: str) -> list[int]:
    ranked = item_popularity.filter(pl.col(count) > 0).sort([count, "item_id"], descending=[True, False])
    return ranked["item_id"].head(POPULAR_ITEMS).to_list()
