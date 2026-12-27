from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import pytest

from session_recommender.artifacts import Artifacts
from session_recommender.config import ExperimentConfig, load_yaml
from session_recommender.recommend import recommend
from session_recommender.schema import Scope
from session_recommender.store import ArtifactStore, EvaluationReport, PublishError, model_fingerprint
from tests.conftest import CONFIGS, Validation

EXPERIMENT = load_yaml(CONFIGS / "ab_v1_1_vs_v2.yaml", ExperimentConfig)


def save_version(
    store: ArtifactStore, artifacts: Artifacts, name: str, reference: str, approved: bool = True
) -> None:
    config = artifacts.config.model_copy(update={"name": name})
    store.save(replace(artifacts, config=config), Scope.FULL)
    store.save_report(
        EvaluationReport(
            candidate=config,
            reference=reference,
            sessions=10,
            candidate_score=0.5,
            reference_score=0.4,
            gain=0.1,
            ci_low=0.05 if approved else -0.05,
            ci_high=0.15,
            approved=approved,
            model_fingerprint=model_fingerprint(artifacts.ranker_models),
        )
    )


@pytest.fixture
def store(tmp_path: Path, rules_artifacts: Artifacts) -> ArtifactStore:
    """`first` is live and `second`, evaluated against it, is ready to be tested."""
    store = ArtifactStore(tmp_path)
    save_version(store, rules_artifacts, "first", reference="baseline")
    save_version(store, rules_artifacts, "second", reference="first")
    store.publish("first")
    return store


def test_loaded_artifacts_recommend_the_same(
    tmp_path: Path, ranker_artifacts: Artifacts, validation: Validation
) -> None:
    store = ArtifactStore(tmp_path)
    store.save(ranker_artifacts, Scope.FULL)
    loaded = store.load(ranker_artifacts.config.name, Scope.FULL)
    assert loaded.config == ranker_artifacts.config
    assert recommend(validation.visible, loaded).equals(recommend(validation.visible, ranker_artifacts))


def test_a_failed_save_keeps_the_previous_artifacts(
    tmp_path: Path, rules_artifacts: Artifacts, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)
    store.save(rules_artifacts, Scope.FULL)
    with monkeypatch.context() as patch:
        patch.setattr("polars.DataFrame.write_parquet", lambda *_: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError, match="full"):
            store.save(rules_artifacts, Scope.FULL)
    assert store.load("v1_1", Scope.FULL).matrices.clicks.equals(rules_artifacts.matrices.clicks)
    assert not list(tmp_path.rglob(".unfinished-*"))


def test_the_first_version_gets_every_session(store: ArtifactStore) -> None:
    deployment = store.load_deployment()
    assert deployment is not None
    assert (deployment.control, deployment.treatment) == ("first", None)


@pytest.mark.parametrize(("adopt", "winner"), [(True, "second"), (False, "first")])
def test_an_experiment_ends_with_one_version(store: ArtifactStore, adopt: bool, winner: str) -> None:
    assert store.publish("second", EXPERIMENT).treatment == "second"
    ended = store.end_experiment(adopt)
    assert (ended.control, ended.treatment, ended.experiment) == (winner, None, None)


def test_a_rejected_version_cannot_go_live(store: ArtifactStore, rules_artifacts: Artifacts) -> None:
    save_version(store, rules_artifacts, "worse", reference="first", approved=False)
    with pytest.raises(PublishError, match="did not beat"):
        store.publish("worse", EXPERIMENT)


def test_a_version_without_evaluation_cannot_go_live(store: ArtifactStore) -> None:
    with pytest.raises(PublishError, match="no offline evaluation"):
        store.publish("unknown", EXPERIMENT)


def test_a_version_changed_after_the_evaluation_cannot_go_live(
    store: ArtifactStore, rules_artifacts: Artifacts
) -> None:
    matrices = rules_artifacts.config.matrices
    clicks = matrices.clicks.model_copy(update={"window_hours": 1})
    changed = rules_artifacts.config.model_copy(
        update={"name": "second", "matrices": matrices.model_copy(update={"clicks": clicks})}
    )
    store.save(replace(rules_artifacts, config=changed), Scope.FULL)
    with pytest.raises(PublishError, match="changed after"):
        store.publish("second", EXPERIMENT)


def test_a_model_changed_after_the_evaluation_cannot_go_live(
    store: ArtifactStore, ranker_artifacts: Artifacts
) -> None:
    save_version(store, ranker_artifacts, "second", reference="first")
    assert ranker_artifacts.ranker_models is not None
    other = {
        event_type: lgb.Booster(model_str=model.model_to_string(num_iteration=1))
        for event_type, model in ranker_artifacts.ranker_models.items()
    }
    config = ranker_artifacts.config.model_copy(update={"name": "second"})
    store.save(replace(ranker_artifacts, config=config, ranker_models=other), Scope.FULL)
    with pytest.raises(PublishError, match="model of second changed"):
        store.publish("second", EXPERIMENT)


def test_a_new_version_needs_an_experiment(store: ArtifactStore) -> None:
    with pytest.raises(PublishError, match="needs an experiment"):
        store.publish("second")


def test_only_one_experiment_at_a_time(store: ArtifactStore) -> None:
    store.publish("second", EXPERIMENT)
    with pytest.raises(PublishError, match="still being tested"):
        store.publish("second", EXPERIMENT)


def test_the_evaluation_must_be_against_the_live_version(
    store: ArtifactStore, rules_artifacts: Artifacts
) -> None:
    save_version(store, rules_artifacts, "third", reference="another")
    with pytest.raises(PublishError, match="evaluated against another"):
        store.publish("third", EXPERIMENT)


def test_there_must_be_an_experiment_to_end(store: ArtifactStore) -> None:
    with pytest.raises(PublishError, match="no experiment"):
        store.end_experiment(adopt=True)
