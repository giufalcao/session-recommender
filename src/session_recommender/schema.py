"""Domain types and the column contract of every table that crosses a module or a file."""

from enum import IntEnum, StrEnum

import polars as pl

LIST_LENGTH = 20
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR


class EventType(IntEnum):
    CLICK = 0
    CART = 1
    ORDER = 2


class Scope(StrEnum):
    """Which events feed the artifacts: the ones used to evaluate, or all of them."""

    VALIDATION = "validation"
    FULL = "full"


# How strongly an event signals interest. Used by the matrices and by the history scores.
INTEREST_WEIGHT = {EventType.CLICK: 1.0, EventType.CART: 6.0, EventType.ORDER: 3.0}

IS_BUY = pl.col("event_type") != EventType.CLICK

ITEM_LIST: pl.DataType = pl.List(pl.Int32)

EVENTS = pl.Schema(
    {"session_id": pl.Int32, "item_id": pl.Int32, "timestamp_s": pl.Int32, "event_type": pl.UInt8}
)
LABELS = pl.Schema([("session_id", pl.Int32), ("event_type", pl.UInt8), ("relevant_items", ITEM_LIST)])
RECOMMENDATIONS = pl.Schema(
    [("session_id", pl.Int32), ("event_type", pl.UInt8), ("recommended_items", ITEM_LIST)]
)
MATRIX = pl.Schema({"item_id": pl.Int32, "neighbor_id": pl.Int32, "weight": pl.Float32, "rank": pl.Int16})
ITEM_POPULARITY = pl.Schema(
    {"item_id": pl.Int32, "item_clicks": pl.UInt32, "item_carts": pl.UInt32, "item_orders": pl.UInt32}
)


def validate_table(table: pl.DataFrame, schema: pl.Schema, name: str) -> pl.DataFrame:
    """Return the table unchanged, or fail naming what differs from the contract."""
    if table.schema != schema:
        raise ValueError(f"{name}: expected {dict(schema)}, got {dict(table.schema)}")
    return table
