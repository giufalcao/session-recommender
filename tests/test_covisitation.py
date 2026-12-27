import polars as pl
import pytest

from session_recommender.config import MatrixConfig, Weighting
from session_recommender.covisitation import build_matrix
from session_recommender.schema import EVENTS, EventType


def events_table(rows: list[tuple[int, int, int, EventType]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=EVENTS, orient="row")


def neighbors_of(matrix: pl.DataFrame, item_id: int) -> dict[int, float]:
    rows = matrix.filter(pl.col("item_id") == item_id).select("neighbor_id", "weight").rows()
    return dict(rows)


UNIFORM = MatrixConfig(window_hours=24, weighting=Weighting.UNIFORM, neighbors_per_item=20)


def test_short_sessions_vote() -> None:
    events = events_table([(1, 10, 0, EventType.CLICK), (1, 11, 60, EventType.CLICK)])
    assert neighbors_of(build_matrix(events, UNIFORM, 20), 10) == {11: 1.0}


def test_only_the_last_30_events_vote() -> None:
    events = events_table([(1, item, item, EventType.CLICK) for item in range(40)])
    items = set(build_matrix(events, UNIFORM, 40)["item_id"])
    assert items == set(range(10, 40))


def test_a_session_votes_once_per_pair() -> None:
    events = events_table(
        [(1, item, second, EventType.CLICK) for second, item in enumerate([10, 11, 10, 11])]
    )
    assert neighbors_of(build_matrix(events, UNIFORM, 20), 10) == {11: 1.0}


def test_no_buys_gives_an_empty_matrix() -> None:
    events = events_table([(1, 10, 0, EventType.CLICK), (1, 11, 60, EventType.CLICK)])
    only_buys = UNIFORM.model_copy(update={"only_buys": True})
    assert build_matrix(events, only_buys, 20).is_empty()


@pytest.mark.parametrize("pairs_per_block", [50, 300_000_000])
@pytest.mark.parametrize("item_partitions", [1, 3])
def test_the_split_in_blocks_does_not_change_the_result(
    events: pl.DataFrame, pairs_per_block: int, item_partitions: int
) -> None:
    sample = events.filter(pl.col("session_id") < 100)
    whole = build_matrix(sample, UNIFORM, 20, item_partitions=1)
    assert build_matrix(sample, UNIFORM, 20, item_partitions, pairs_per_block).equals(whole)
