"""The one path from sessions to lists. The offline evaluation and the API both call it."""

from collections.abc import Callable

import polars as pl

from session_recommender.artifacts import Artifacts
from session_recommender.candidates import build_candidates, rank_by_rules, summarize_history
from session_recommender.features import build_features
from session_recommender.ranker import rank_by_model
from session_recommender.schema import LIST_LENGTH, RECOMMENDATIONS, validate_table

SESSION_CHUNKS = 8


def recommend(sessions: pl.DataFrame, artifacts: Artifacts) -> pl.DataFrame:
    """20 items per session and event type."""
    history = summarize_history(sessions)
    recommendations = _recommend_by_rules(history, artifacts)
    if artifacts.ranker_models is not None:
        features = _build_ranker_features(sessions, history, recommendations, artifacts)
        recommendations = _fill_lists(rank_by_model(features, artifacts.ranker_models), recommendations)
    return recommendations.sort("session_id", "event_type")


def build_training_features(sessions: pl.DataFrame, artifacts: Artifacts) -> pl.DataFrame:
    """The features the ranker will see when it recommends, for sessions with known labels."""
    history = summarize_history(sessions)
    return _build_ranker_features(sessions, history, _recommend_by_rules(history, artifacts), artifacts)


def in_chunks(
    sessions: pl.DataFrame, step: Callable[[pl.DataFrame], pl.DataFrame], chunks: int = SESSION_CHUNKS
) -> pl.DataFrame:
    """Run a step over groups of whole sessions, to bound its memory."""
    parts = [sessions.filter(pl.col("session_id") % chunks == chunk) for chunk in range(chunks)]
    return pl.concat([step(part) for part in parts if not part.is_empty()])


def _recommend_by_rules(history: pl.DataFrame, artifacts: Artifacts) -> pl.DataFrame:
    matrices = artifacts.matrices.limit_neighbors(artifacts.config.matrices)
    return rank_by_rules(
        build_candidates(history, matrices), artifacts.popular_clicks, artifacts.popular_orders
    )


def _build_ranker_features(
    sessions: pl.DataFrame, history: pl.DataFrame, by_rules: pl.DataFrame, artifacts: Artifacts
) -> pl.DataFrame:
    return build_features(
        sessions=sessions,
        history=history,
        candidates=build_candidates(history, artifacts.matrices),
        matrices=artifacts.matrices,
        rule_recommendations=by_rules,
        item_popularity=artifacts.item_popularity,
    )


def _fill_lists(ranked: pl.DataFrame, by_rules: pl.DataFrame) -> pl.DataFrame:
    """Complete the short lists of the ranker with the items of the rules."""
    filled = by_rules.join(
        ranked.rename({"recommended_items": "ranked_items"}), on=["session_id", "event_type"], how="left"
    ).select(
        "session_id",
        "event_type",
        recommended_items=pl.concat_list(
            pl.col("ranked_items").fill_null(pl.lit([], dtype=pl.List(pl.Int32))), "recommended_items"
        )
        .list.unique(maintain_order=True)
        .list.head(LIST_LENGTH),
    )
    return validate_table(filled, RECOMMENDATIONS, "recommendations")
