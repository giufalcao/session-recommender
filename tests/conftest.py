import os
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl
import pytest

from session_recommender.artifacts import Artifacts, build_artifacts
from session_recommender.config import RankerConfig, RecommenderConfig, load_yaml
from session_recommender.ingest import read_events
from session_recommender.ranker import train_ranker
from session_recommender.recommend import build_training_features
from session_recommender.split import split_by_time, truncate_sessions
from tests.synthetic import write_raw_events

CONFIGS = Path(__file__).parents[1] / "configs"


@dataclass(frozen=True)
class Validation:
    past: pl.DataFrame
    visible: pl.DataFrame
    labels: pl.DataFrame

    @property
    def events(self) -> pl.DataFrame:
        return pl.concat([self.past, self.visible])


@pytest.fixture(scope="session")
def raw_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic events, or the real sample named by PARITY_RAW_PATH."""
    if real := os.environ.get("PARITY_RAW_PATH"):
        return Path(real)
    return write_raw_events(tmp_path_factory.mktemp("raw") / "train.jsonl")


@pytest.fixture(scope="session")
def events(raw_path: Path) -> pl.DataFrame:
    return read_events(raw_path)


@pytest.fixture(scope="session")
def validation(events: pl.DataFrame) -> Validation:
    past, held_out = split_by_time(events)
    return Validation(past, *truncate_sessions(held_out))


@pytest.fixture(scope="session")
def rules_artifacts(validation: Validation) -> Artifacts:
    config = load_yaml(CONFIGS / "v1_1.yaml", RecommenderConfig)
    return build_artifacts(validation.events, validation.visible, config)


@pytest.fixture(scope="session")
def ranker_artifacts(validation: Validation) -> Artifacts:
    config = load_yaml(CONFIGS / "v2.yaml", RecommenderConfig)
    assert config.ranker is not None
    small = RankerConfig(**{**config.ranker.model_dump(), "max_trees": 20})
    artifacts = build_artifacts(validation.events, validation.visible, config)
    features = build_training_features(validation.visible, artifacts)
    return replace(artifacts, ranker_models=train_ranker(features, validation.labels, small))
