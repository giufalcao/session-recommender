"""Local validation: hold out the last days, cut each session and label what came after the cut."""

import numpy as np
import polars as pl

from session_recommender.schema import IS_BUY, LABELS, SECONDS_PER_DAY, EventType, validate_table

VALIDATION_DAYS = 7
SPLIT_SEED = 42


def select_recent_sessions(events: pl.DataFrame, days: int = VALIDATION_DAYS) -> pl.DataFrame:
    """Events of the sessions that started in the last `days`."""
    started_at = pl.col("timestamp_s").first().over("session_id")
    return events.filter(started_at > _cutoff(events, days))


def split_by_time(events: pl.DataFrame, days: int = VALIDATION_DAYS) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Past events and held-out sessions. A past session that crosses the cutoff is trimmed at it."""
    recent = select_recent_sessions(events, days)
    past = events.join(recent.select("session_id").unique(), on="session_id", how="anti")
    past = _drop_single_event_sessions(past.filter(pl.col("timestamp_s") < _cutoff(events, days)))
    known_items = past.select(pl.col("item_id").unique())
    held_out = recent.join(known_items, on="item_id", how="semi", maintain_order="left")
    return past, _drop_single_event_sessions(held_out)


def truncate_sessions(held_out: pl.DataFrame, seed: int = SPLIT_SEED) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cut every session at a random point: the visible events, and labels from the events after it.

    The click label is only the next click. Cart and order labels are every item carted or ordered.
    """
    lengths = held_out.group_by("session_id", maintain_order=True).len()
    cuts = np.random.default_rng(seed).integers(1, lengths["len"].to_numpy())
    events = held_out.with_columns(position=pl.int_range(pl.len()).over("session_id")).join(
        lengths.select("session_id", cut=pl.Series(cuts)), on="session_id", maintain_order="left"
    )
    visible = events.filter(pl.col("position") < pl.col("cut")).drop("position", "cut")
    future = events.filter(pl.col("position") >= pl.col("cut"))

    next_click = (
        future.filter(~IS_BUY)
        .group_by("session_id", "event_type")
        .agg(relevant_items=pl.col("item_id").sort_by("position").first().implode())
    )
    future_buys = (
        future.filter(IS_BUY)
        .group_by("session_id", "event_type")
        .agg(relevant_items=pl.col("item_id").unique().sort())
    )
    labels = pl.concat([next_click, future_buys]).sort("session_id", "event_type")
    return visible, validate_table(labels, LABELS, "labels")


def halve_sessions(visible: pl.DataFrame, seed: int = SPLIT_SEED) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Session ids to train the ranker and session ids to evaluate it. No session is in both."""
    session_ids = visible.select(pl.col("session_id").unique()).sort("session_id")
    is_evaluation = pl.col("session_id").hash(seed) % 2 == 0
    return session_ids.filter(~is_evaluation), session_ids.filter(is_evaluation)


def select_training_sessions(
    training_ids: pl.DataFrame, labels: pl.DataFrame, click_sessions: int, seed: int = SPLIT_SEED
) -> pl.DataFrame:
    """Every training session with a cart or order label, plus a sample of the others."""
    has_buy_label = labels.filter(pl.col("event_type") != EventType.CLICK).select("session_id").unique()
    with_buy = training_ids.join(has_buy_label, on="session_id", how="semi")
    without_buy = training_ids.join(has_buy_label, on="session_id", how="anti")
    sampled = without_buy.sample(n=min(click_sessions, without_buy.height), seed=seed)
    return pl.concat([with_buy, sampled]).sort("session_id")


def _cutoff(events: pl.DataFrame, days: int) -> int:
    return int(events.select(pl.col("timestamp_s").max()).item()) - days * SECONDS_PER_DAY


def _drop_single_event_sessions(events: pl.DataFrame) -> pl.DataFrame:
    return events.filter(pl.len().over("session_id") >= 2)
