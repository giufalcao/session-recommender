from dataclasses import replace

import polars as pl

from session_recommender.artifacts import Artifacts
from session_recommender.config import RankerConfig
from session_recommender.ranker import train_ranker
from session_recommender.recommend import build_training_features, recommend
from session_recommender.schema import LIST_LENGTH, EventType
from tests.conftest import Validation

CONFIG = RankerConfig(
    neighbors_per_item=40,
    learning_rate=0.05,
    max_trees=10,
    num_leaves=15,
    click_training_sessions=1000,
    max_sessions_per_model=300,
)


def test_training_does_not_depend_on_the_row_order(
    validation: Validation, ranker_artifacts: Artifacts
) -> None:
    features = build_training_features(validation.visible, ranker_artifacts)
    shuffled = features.sample(fraction=1, shuffle=True, seed=1)
    first, second = (train_ranker(table, validation.labels, CONFIG) for table in (features, shuffled))
    for event_type in EventType:
        assert first[event_type].model_to_string() == second[event_type].model_to_string()


def test_every_list_is_full_and_has_no_repeats(validation: Validation, ranker_artifacts: Artifacts) -> None:
    lists = recommend(validation.visible, ranker_artifacts)
    assert lists.height == validation.visible["session_id"].n_unique() * len(EventType)
    sizes = lists.select(
        length=pl.col("recommended_items").list.len(), unique=pl.col("recommended_items").list.n_unique()
    )
    assert (sizes["length"] == LIST_LENGTH).all()
    assert (sizes["unique"] == LIST_LENGTH).all()


def test_the_ranker_changes_the_lists(validation: Validation, ranker_artifacts: Artifacts) -> None:
    rules = recommend(validation.visible, replace(ranker_artifacts, ranker_models=None))
    assert not recommend(validation.visible, ranker_artifacts).equals(rules)
