"""Parameters of one recommender version. A version is a YAML file, not a copy of the code."""

from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Weighting(StrEnum):
    """How much one pair of events is worth in a co-visitation matrix."""

    UNIFORM = "uniform"
    EVENT_TYPE = "event_type"  # a cart neighbor is worth more than a clicked one
    RECENCY = "recency"  # pairs closer to the end of the data are worth more
    TIME_GAP = "time_gap"  # events closer to each other are worth more


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MatrixConfig(StrictModel):
    window_hours: int = Field(gt=0)
    weighting: Weighting
    neighbors_per_item: int = Field(gt=0)
    only_buys: bool = False  # both items of the pair were carted or ordered
    only_buy_neighbors: bool = False  # only the neighbor has to be
    forward_only: bool = False  # the neighbor comes after the item


class MatrixSet(StrictModel):
    clicks: MatrixConfig
    carts_orders: MatrixConfig
    buy_to_buy: MatrixConfig
    buy_forward: MatrixConfig | None = None


class RankerConfig(StrictModel):
    neighbors_per_item: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    max_trees: int = Field(gt=0)
    num_leaves: int = Field(gt=1)
    click_training_sessions: int = Field(gt=0)
    max_sessions_per_model: int = Field(gt=0)


class RecommenderConfig(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    matrices: MatrixSet
    ranker: RankerConfig | None = None

    @model_validator(mode="after")
    def ranker_needs_every_matrix(self) -> Self:
        if self.ranker is not None and self.matrices.buy_forward is None:
            raise ValueError("the ranker reads the buy_forward matrix, so the configuration must define it")
        return self


class ExperimentConfig(StrictModel):
    """The A/B test, written before any result is seen."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    treatment_share: float = Field(gt=0, lt=1)
    sessions_per_variant: int = Field(gt=0)
    max_p95_latency_ms: float = Field(gt=0)
    max_error_rate: float = Field(ge=0, lt=1)
    max_popular_share_increase: float = Field(ge=0)


def load_yaml[Model: BaseModel](path: Path, model: type[Model]) -> Model:
    return model.model_validate(yaml.safe_load(path.read_text()))
