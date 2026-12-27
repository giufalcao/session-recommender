"""Co-visitation matrices: for each item, the items that show up in the same sessions."""

from collections.abc import Callable
from dataclasses import dataclass, fields

import polars as pl

from session_recommender.config import MatrixConfig, MatrixSet, Weighting
from session_recommender.schema import INTEREST_WEIGHT, IS_BUY, MATRIX, SECONDS_PER_HOUR, validate_table

EVENTS_PER_SESSION = 30
ITEM_PARTITIONS = 6
PAIRS_PER_BLOCK = 300_000_000
BLOCKS_BEFORE_MERGE = 8


@dataclass(frozen=True)
class Matrices:
    clicks: pl.DataFrame
    carts_orders: pl.DataFrame
    buy_to_buy: pl.DataFrame
    buy_forward: pl.DataFrame | None

    def tables(self) -> dict[str, pl.DataFrame]:
        """The matrices this version has, by name."""
        named = {field.name: getattr(self, field.name) for field in fields(self)}
        return {name: table for name, table in named.items() if table is not None}

    def transform(self, change: Callable[[str, pl.DataFrame], pl.DataFrame]) -> "Matrices":
        return Matrices(
            clicks=change("clicks", self.clicks),
            carts_orders=change("carts_orders", self.carts_orders),
            buy_to_buy=change("buy_to_buy", self.buy_to_buy),
            buy_forward=None if self.buy_forward is None else change("buy_forward", self.buy_forward),
        )

    def limit_neighbors(self, matrix_set: MatrixSet) -> "Matrices":
        """Keep only the neighbors the rules use. The ranker reads longer lists of the same matrices."""
        return self.transform(
            lambda name, table: table.filter(pl.col("rank") < getattr(matrix_set, name).neighbors_per_item)
        )


def build_matrices(events: pl.DataFrame, matrix_set: MatrixSet, min_neighbors: int = 0) -> Matrices:
    """Build every matrix of the set, keeping at least `min_neighbors` neighbors per item."""

    def build(config: MatrixConfig) -> pl.DataFrame:
        return build_matrix(events, config, max(config.neighbors_per_item, min_neighbors))

    return Matrices(
        clicks=build(matrix_set.clicks),
        carts_orders=build(matrix_set.carts_orders),
        buy_to_buy=build(matrix_set.buy_to_buy),
        buy_forward=None if matrix_set.buy_forward is None else build(matrix_set.buy_forward),
    )


def build_matrix(
    events: pl.DataFrame,
    config: MatrixConfig,
    neighbors_per_item: int,
    item_partitions: int = ITEM_PARTITIONS,
    pairs_per_block: int = PAIRS_PER_BLOCK,
) -> pl.DataFrame:
    """Top neighbors per item. Each session gives a pair one vote: its heaviest occurrence.

    The self-join of sessions is split in session blocks and item partitions, so memory stays bounded.
    """
    last_events = _keep_last_events(events.filter(IS_BUY) if config.only_buys else events)
    blocks = _assign_blocks(last_events, pairs_per_block).partition_by("block", include_key=False)
    if not blocks:
        return MATRIX.to_frame()
    pair_weight = _pair_weight(config.weighting, events)
    is_pair = _pair_condition(config)

    partitions = []
    for partition in range(item_partitions):
        votes: list[pl.DataFrame] = []
        for block in blocks:
            items = block.filter(pl.col("item_id") % item_partitions == partition)
            neighbors = block.filter(IS_BUY) if config.only_buy_neighbors else block
            votes.append(
                items.join(neighbors, on="session_id", suffix="_neighbor")
                .rename({"item_id_neighbor": "neighbor_id"})
                .filter(is_pair)
                .with_columns(weight=pair_weight)
                .group_by("session_id", "item_id", "neighbor_id")
                .agg(pl.col("weight").max())
                .group_by("item_id", "neighbor_id")
                .agg(pl.col("weight").sum())
            )
            if len(votes) >= BLOCKS_BEFORE_MERGE:
                votes = [_sum_votes(votes)]
        partitions.append(_keep_top_neighbors(_sum_votes(votes), neighbors_per_item))
    return validate_table(pl.concat(partitions).sort("item_id", "rank"), MATRIX, "matrix")


def _keep_last_events(events: pl.DataFrame) -> pl.DataFrame:
    # Count down to the end: `pl.len() - EVENTS_PER_SESSION` would wrap around in shorter sessions,
    # because `pl.len()` is unsigned.
    events_until_end = pl.len().over("session_id") - pl.int_range(pl.len()).over("session_id")
    return events.filter(events_until_end <= EVENTS_PER_SESSION)


def _assign_blocks(events: pl.DataFrame, pairs_per_block: int) -> pl.DataFrame:
    """Group whole sessions in blocks of about `pairs_per_block` pairs."""
    pairs_so_far = pl.col("len").cast(pl.Int64).pow(2).cum_sum()
    blocks = (
        events.group_by("session_id")
        .len()
        .sort("session_id")
        .select("session_id", block=pairs_so_far // pairs_per_block)
    )
    return events.join(blocks, on="session_id", maintain_order="left")


def _pair_condition(config: MatrixConfig) -> pl.Expr:
    gap_s = pl.col("timestamp_s_neighbor") - pl.col("timestamp_s")
    condition = (pl.col("item_id") != pl.col("neighbor_id")) & (
        gap_s.abs() < config.window_hours * SECONDS_PER_HOUR
    )
    return condition & (gap_s > 0) if config.forward_only else condition


def _pair_weight(weighting: Weighting, events: pl.DataFrame) -> pl.Expr:
    match weighting:
        case Weighting.UNIFORM:
            weight = pl.lit(1.0)
        case Weighting.EVENT_TYPE:
            weight = pl.col("event_type_neighbor").replace_strict(INTEREST_WEIGHT, return_dtype=pl.Float32)
        case Weighting.RECENCY:
            first, last = events.select(
                first=pl.col("timestamp_s").min(), last=pl.col("timestamp_s").max()
            ).row(0)
            weight = 1 + 3 * (pl.col("timestamp_s") - first) / max(last - first, 1)
        case Weighting.TIME_GAP:
            gap_s = (pl.col("timestamp_s") - pl.col("timestamp_s_neighbor")).abs()
            weight = 0.5 ** (gap_s / SECONDS_PER_HOUR)
    return weight.cast(pl.Float32)


def _sum_votes(votes: list[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat(votes).group_by("item_id", "neighbor_id").agg(pl.col("weight").sum())


def _keep_top_neighbors(votes: pl.DataFrame, neighbors_per_item: int) -> pl.DataFrame:
    return (
        votes.sort(["item_id", "weight", "neighbor_id"], descending=[False, True, False])
        .group_by("item_id", maintain_order=True)
        .head(neighbors_per_item)
        .with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int16).over("item_id"))
    )
