"""LightGBM ranker: one model per event type, over the same features."""

from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from session_recommender.config import RankerConfig
from session_recommender.features import CANDIDATE_KEY, FEATURES
from session_recommender.schema import LIST_LENGTH, EventType

type RankerModels = dict[EventType, lgb.Booster]

TRAINING_SEED = 42
EARLY_STOPPING_ROUNDS = 30
EARLY_STOPPING_FRACTION = 10  # one session in ten decides when to stop


def train_ranker(features: pl.DataFrame, labels: pl.DataFrame, config: RankerConfig) -> RankerModels:
    return {
        event_type: _train_model(_add_target(features, labels, event_type), config)
        for event_type in EventType
    }


def rank_by_model(features: pl.DataFrame, models: RankerModels) -> pl.DataFrame:
    """The best candidates per session and event type. Sessions with few candidates get short lists."""
    matrix = features.select(FEATURES).to_numpy()
    lists = [
        features.select(CANDIDATE_KEY)
        .with_columns(score=pl.Series(np.asarray(models[event_type].predict(matrix))))
        .sort(["session_id", "score", "item_id"], descending=[False, True, False])
        .group_by("session_id", maintain_order=True)
        .agg(recommended_items=pl.col("item_id").head(LIST_LENGTH))
        .select(
            "session_id", pl.lit(event_type.value, dtype=pl.UInt8).alias("event_type"), "recommended_items"
        )
        for event_type in EventType
    ]
    return pl.concat(lists)


def _add_target(features: pl.DataFrame, labels: pl.DataFrame, event_type: EventType) -> pl.DataFrame:
    """Mark the relevant candidates. Sessions without any have nothing to teach, so they are dropped."""
    relevant = (
        labels.filter(pl.col("event_type") == event_type)
        .select("session_id", item_id="relevant_items")
        .explode("item_id")
        .with_columns(is_relevant=pl.lit(1, dtype=pl.Int8))
    )
    return (
        features.join(relevant, on=CANDIDATE_KEY, how="left", maintain_order="left")
        .with_columns(pl.col("is_relevant").fill_null(0))
        .filter(pl.col("is_relevant").max().over("session_id") > 0)
    )


def _train_model(examples: pl.DataFrame, config: RankerConfig) -> lgb.Booster:
    session_ids = examples.select(pl.col("session_id").unique()).sort("session_id")
    sampled = session_ids.sample(n=min(config.max_sessions_per_model, session_ids.height), seed=TRAINING_SEED)
    examples = examples.join(sampled, on="session_id", how="semi").sort(CANDIDATE_KEY)
    stops_training = pl.col("session_id").hash(TRAINING_SEED + 1) % EARLY_STOPPING_FRACTION == 0
    training, stopping = examples.filter(~stops_training), examples.filter(stops_training)
    if training.is_empty() or stopping.is_empty():
        raise ValueError(f"not enough labeled sessions to train a model: {session_ids.height}")

    training_data = _to_dataset(training)
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [LIST_LENGTH],
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": 50,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "seed": TRAINING_SEED,
        "verbosity": -1,
    }
    return lgb.train(
        params,
        training_data,
        num_boost_round=config.max_trees,
        valid_sets=[_to_dataset(stopping, reference=training_data)],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def _to_dataset(examples: pl.DataFrame, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    return lgb.Dataset(
        examples.select(FEATURES).to_numpy(),
        label=examples["is_relevant"].to_numpy(),
        group=examples.group_by("session_id", maintain_order=True).len()["len"].to_numpy(),
        feature_name=FEATURES,
        reference=reference,
    )
