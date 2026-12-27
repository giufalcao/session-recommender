"""What the ranker knows about each candidate. Everything comes from the visible part of the session."""

import polars as pl

from session_recommender.candidates import count_votes
from session_recommender.covisitation import Matrices
from session_recommender.schema import EventType

CANDIDATES_PER_SOURCE = 40
CANDIDATE_KEY = ["session_id", "item_id"]

ITEM_IN_SESSION = ["is_seen", "clicks", "carts", "orders", "click_score", "buy_score"]
ITEM_RECENCY = ["events_after", "seconds_after"]
VOTES = [
    f"{matrix}_{measure}"
    for matrix in ("clicks", "carts_orders", "buy_to_buy", "buy_forward")
    for measure in ("votes", "vote_weight")
]
LAST_ITEM = ["last_item_clicks_weight", "last_item_carts_orders_weight"]
LIST_POSITIONS = [
    "click_neighbor_position",
    "buy_neighbor_position",
    "click_rule_position",
    "buy_rule_position",
]
SESSION = ["session_events", "session_items", "session_seconds", "session_carts", "session_orders"]
POPULARITY = ["item_clicks", "item_carts", "item_orders"]

ZERO_WHEN_MISSING = [*ITEM_IN_SESSION, *VOTES, *LAST_ITEM, *POPULARITY]
FEATURES = [*ZERO_WHEN_MISSING, *ITEM_RECENCY, *LIST_POSITIONS, *SESSION]


def build_features(
    sessions: pl.DataFrame,
    history: pl.DataFrame,
    candidates: pl.DataFrame,
    matrices: Matrices,
    rule_recommendations: pl.DataFrame,
    item_popularity: pl.DataFrame,
) -> pl.DataFrame:
    """One row per session and candidate item, with the columns of FEATURES."""
    bought = history.filter("is_buy")
    last_items = sessions.group_by("session_id", maintain_order=True).last()
    voters = {name: bought if name == "buy_to_buy" else history for name in matrices.tables()}
    per_candidate = [
        history.with_columns(is_seen=pl.lit(1)),
        *[
            count_votes(voters[name], matrix).rename(
                {"votes": f"{name}_votes", "vote_weight": f"{name}_vote_weight"}
            )
            for name, matrix in matrices.tables().items()
        ],
        _neighbor_weight(last_items, matrices.clicks, "last_item_clicks_weight"),
        _neighbor_weight(last_items, matrices.carts_orders, "last_item_carts_orders_weight"),
        _list_positions(_first(candidates, "click_neighbors"), "click_neighbor_position"),
        _list_positions(_first(candidates, "buy_neighbors"), "buy_neighbor_position"),
        _list_positions(_rule_list(rule_recommendations, EventType.CLICK), "click_rule_position"),
        _list_positions(_rule_list(rule_recommendations, EventType.ORDER), "buy_rule_position"),
    ]
    features = _list_candidates(candidates)
    for table in per_candidate:
        features = features.join(table, on=CANDIDATE_KEY, how="left")
    return (
        features.join(_summarize_sessions(sessions), on="session_id", how="left")
        .join(item_popularity, on="item_id", how="left")
        .with_columns(pl.col(ZERO_WHEN_MISSING).fill_null(0))
        .select(*CANDIDATE_KEY, pl.col(FEATURES).cast(pl.Float32))
    )


def _list_candidates(candidates: pl.DataFrame) -> pl.DataFrame:
    sources = [
        pl.col(source).list.head(CANDIDATES_PER_SOURCE)
        for source in ("history", "click_neighbors", "buy_neighbors")
    ]
    item_ids = pl.concat_list(sources).list.unique(maintain_order=True)
    return candidates.select("session_id", item_id=item_ids).explode("item_id")


def _summarize_sessions(sessions: pl.DataFrame) -> pl.DataFrame:
    return sessions.group_by("session_id").agg(
        session_events=pl.len(),
        session_items=pl.col("item_id").n_unique(),
        session_seconds=pl.col("timestamp_s").max() - pl.col("timestamp_s").min(),
        session_carts=(pl.col("event_type") == EventType.CART).sum(),
        session_orders=(pl.col("event_type") == EventType.ORDER).sum(),
    )


def _neighbor_weight(last_items: pl.DataFrame, matrix: pl.DataFrame, name: str) -> pl.DataFrame:
    return (
        last_items.select("session_id", "item_id")
        .join(matrix, on="item_id")
        .select("session_id", item_id="neighbor_id", weight="weight")
        .rename({"weight": name})
    )


def _first(candidates: pl.DataFrame, source: str) -> pl.DataFrame:
    return candidates.select("session_id", item_id=pl.col(source).list.head(CANDIDATES_PER_SOURCE))


def _rule_list(rule_recommendations: pl.DataFrame, event_type: EventType) -> pl.DataFrame:
    return rule_recommendations.filter(pl.col("event_type") == event_type).select(
        "session_id", item_id="recommended_items"
    )


def _list_positions(lists: pl.DataFrame, name: str) -> pl.DataFrame:
    return (
        lists.explode("item_id")
        .drop_nulls("item_id")
        .with_columns(pl.int_range(pl.len()).over("session_id").alias(name))
    )
