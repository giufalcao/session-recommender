"""Candidate items of each session and the list the rules make from them."""

import polars as pl

from session_recommender.covisitation import Matrices
from session_recommender.schema import (
    INTEREST_WEIGHT,
    ITEM_LIST,
    LIST_LENGTH,
    RECOMMENDATIONS,
    EventType,
    validate_table,
)

BUY_TO_BUY_BONUS = 0.1
MAX_NEIGHBOR_CANDIDATES = 100


def summarize_history(sessions: pl.DataFrame) -> pl.DataFrame:
    """One row per session and item seen: how recently, how often and how strongly."""
    position = pl.int_range(pl.len()).over("session_id")
    events_after = pl.len().over("session_id") - 1 - position
    recency = position / (pl.len().over("session_id") - 1).clip(lower_bound=1)  # 0 = oldest, 1 = newest
    interest = pl.col("event_type").replace_strict(INTEREST_WEIGHT, return_dtype=pl.Float64)
    return (
        sessions.with_columns(
            position=position,
            events_after=events_after,
            seconds_after=pl.col("timestamp_s").max().over("session_id") - pl.col("timestamp_s"),
            click_score=(2.0 ** (0.1 + 0.9 * recency) - 1.0) * interest,
            buy_score=(2.0 ** (0.5 + 0.5 * recency) - 1.0) * interest,
        )
        .group_by("session_id", "item_id")
        .agg(
            pl.col("events_after", "seconds_after").min(),
            pl.col("click_score", "buy_score").sum(),
            clicks=(pl.col("event_type") == EventType.CLICK).sum(),
            carts=(pl.col("event_type") == EventType.CART).sum(),
            orders=(pl.col("event_type") == EventType.ORDER).sum(),
        )
        .with_columns(is_buy=(pl.col("carts") + pl.col("orders")) > 0)
    )


def count_votes(items: pl.DataFrame, matrix: pl.DataFrame) -> pl.DataFrame:
    """Votes each neighbor gets from the items of a session: how many, and their total weight."""
    return (
        items.select("session_id", "item_id")
        .join(matrix.select("item_id", "neighbor_id", "weight"), on="item_id")
        .group_by("session_id", "neighbor_id")
        .agg(votes=pl.len(), vote_weight=pl.col("weight").sum())
        .rename({"neighbor_id": "item_id"})
    )


def build_candidates(history: pl.DataFrame, matrices: Matrices) -> pl.DataFrame:
    """One row per session, with its history in three orders and its new items in two."""
    bought = history.filter("is_buy")
    buy_to_buy_votes = count_votes(bought, matrices.buy_to_buy)
    buy_votes = [count_votes(history, matrices.carts_orders), buy_to_buy_votes]
    if matrices.buy_forward is not None:
        buy_votes.append(count_votes(history, matrices.buy_forward))
    all_buy_votes = (
        pl.concat(buy_votes).group_by("session_id", "item_id").agg(pl.col("votes", "vote_weight").sum())
    )
    boosted_buy_scores = (
        pl.concat(
            [
                history.select("session_id", "item_id", "buy_score"),
                buy_to_buy_votes.select(
                    "session_id", "item_id", buy_score=pl.col("votes") * BUY_TO_BUY_BONUS
                ),
            ]
        )
        .group_by("session_id", "item_id")
        .agg(pl.col("buy_score").sum())
    )
    most_recent = history.with_columns(recency=-pl.col("events_after").cast(pl.Int64))
    lists = [
        _rank_items(most_recent, ["recency"], "history"),
        _rank_items(history, ["click_score"], "history_by_click_score", LIST_LENGTH),
        _rank_items(boosted_buy_scores, ["buy_score"], "history_by_buy_score", LIST_LENGTH),
        _rank_neighbors(count_votes(history, matrices.clicks), history, "click_neighbors"),
        _rank_neighbors(all_buy_votes, history, "buy_neighbors"),
    ]
    candidates = history.group_by("session_id").agg(unique_items=pl.len())
    for ranked in lists:
        candidates = candidates.join(ranked, on="session_id", how="left")
    no_items = pl.lit([], dtype=ITEM_LIST)
    return candidates.with_columns(pl.col("click_neighbors", "buy_neighbors").fill_null(no_items))


def rank_by_rules(
    candidates: pl.DataFrame, popular_clicks: list[int], popular_orders: list[int]
) -> pl.DataFrame:
    """The 20 items of each list: history first, then neighbors, then popular items.

    A session that already saw 20 different items gets only its history, by score. Carts and orders
    share one list.
    """
    is_long = pl.col("unique_items") >= LIST_LENGTH

    def pick(by_score: str, neighbors: str, popular: list[int]) -> pl.Expr:
        padded = pl.concat_list("history", neighbors, _constant_list(popular))
        return (
            pl.when(is_long)
            .then(by_score)
            .otherwise(padded.list.unique(maintain_order=True))
            .list.head(LIST_LENGTH)
        )

    clicks = pick("history_by_click_score", "click_neighbors", popular_clicks)
    buys = pick("history_by_buy_score", "buy_neighbors", popular_orders)
    lists = [
        candidates.select(
            "session_id",
            event_type=pl.lit(event_type.value, dtype=pl.UInt8),
            recommended_items=buys if event_type != EventType.CLICK else clicks,
        )
        for event_type in EventType
    ]
    return validate_table(pl.concat(lists), RECOMMENDATIONS, "recommendations")


def _rank_items(items: pl.DataFrame, scores: list[str], name: str, limit: int | None = None) -> pl.DataFrame:
    """Items of each session as a list, best score first. The item id breaks ties."""
    ordered = items.sort(
        ["session_id", *scores, "item_id"], descending=[False, *[True] * len(scores), False]
    ).group_by("session_id", maintain_order=True)
    item_ids = pl.col("item_id") if limit is None else pl.col("item_id").head(limit)
    return ordered.agg(item_ids.alias(name))


def _rank_neighbors(votes: pl.DataFrame, history: pl.DataFrame, name: str) -> pl.DataFrame:
    unseen = votes.join(history, on=["session_id", "item_id"], how="anti")
    return _rank_items(unseen, ["votes", "vote_weight"], name, MAX_NEIGHBOR_CANDIDATES)


def _constant_list(items: list[int]) -> pl.Expr:
    return pl.lit(pl.Series([items], dtype=ITEM_LIST)).first()
