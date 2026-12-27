"""Raw JSON Lines to a typed events table."""

import io
from collections.abc import Iterator
from pathlib import Path

import polars as pl

from session_recommender.schema import EVENTS, EventType, validate_table

RAW_SCHEMA = pl.Schema(
    [
        ("session", pl.Int32),
        ("events", pl.List(pl.Struct({"aid": pl.Int32, "ts": pl.Int64, "type": pl.String}))),
    ]
)
RAW_EVENT_TYPES = {"clicks": EventType.CLICK, "carts": EventType.CART, "orders": EventType.ORDER}
DEFAULT_BLOCK_BYTES = 512 * 2**20


def read_events(path: Path, block_bytes: int = DEFAULT_BLOCK_BYTES) -> pl.DataFrame:
    """Parse the file block by block, so the JSON never sits in memory as a whole."""
    tables = [_parse_block(block) for block in _read_line_blocks(path, block_bytes)]
    if not tables:
        raise ValueError(f"{path} has no sessions")
    return validate_table(pl.concat(tables, rechunk=True), EVENTS, "events")


def check_events(events: pl.DataFrame) -> None:
    """Fail if the data breaks an assumption the next steps rely on."""
    same_session = pl.col("session_id").diff() == 0
    problems = events.select(
        nulls=pl.sum_horizontal(pl.all().null_count()),
        sessions_out_of_order=(pl.col("session_id").diff() < 0).sum(),
        time_going_back=((pl.col("timestamp_s").diff() < 0) & same_session).sum(),
    ).row(0, named=True)
    found = {name: count for name, count in problems.items() if count}
    if found:
        raise ValueError(f"events failed the quality check: {found}")


def _read_line_blocks(path: Path, block_bytes: int) -> Iterator[bytes]:
    """Yield blocks of about `block_bytes` that always end at a line break."""
    incomplete_line = b""
    with path.open("rb") as file:
        while block := file.read(block_bytes):
            block = incomplete_line + block
            end = block.rfind(b"\n") + 1
            incomplete_line = block[end:]
            if end:
                yield block[:end]
    if incomplete_line.strip():
        yield incomplete_line


def _parse_block(block: bytes) -> pl.DataFrame:
    return (
        pl.read_ndjson(io.BytesIO(block), schema=RAW_SCHEMA)
        .explode("events")
        .unnest("events")
        .select(
            session_id="session",
            item_id="aid",
            timestamp_s=(pl.col("ts") // 1000).cast(pl.Int32),
            event_type=pl.col("type").replace_strict(RAW_EVENT_TYPES, return_dtype=pl.UInt8),
        )
    )
