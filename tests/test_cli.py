"""The whole pipeline by its commands, up to the decision of an A/B test."""

import json
from pathlib import Path

import polars as pl
import pytest
import yaml
from fastapi.testclient import TestClient

from session_recommender.api import create_app
from session_recommender.cli import Pipeline, main
from session_recommender.replay import replay_sessions
from session_recommender.schema import Scope
from session_recommender.store import ArtifactStore, EvaluationReport
from tests.conftest import CONFIGS, Validation


def test_pipeline(
    raw_path: Path, tmp_path: Path, validation: Validation, capsys: pytest.CaptureFixture[str]
) -> None:
    artifacts = tmp_path / "artifacts"

    def run(*arguments: str) -> str:
        main(["--data", str(tmp_path / "data"), "--artifacts", str(artifacts), *arguments])
        return capsys.readouterr().out

    run("ingest", str(raw_path))
    run("split")
    for name in ("v1", "v1_1", "v2"):
        run("build", str(CONFIGS / f"{name}.yaml"), "--scope", "validation")
    with pytest.raises(ValueError, match="run `train` first"):
        run("evaluate", "v2", "--reference", "v1_1")
    run("train", "v2")
    for name, reference in (("v1_1", "v1"), ("v2", "v1_1")):
        run("evaluate", name, "--reference", reference)
        run("build", str(CONFIGS / f"{name}.yaml"), "--scope", "full")
        approve(artifacts / name / "evaluation.json")

    run("publish", "v1_1")
    run("publish", "v2", "--experiment", str(CONFIGS / "ab_v1_1_vs_v2.yaml"))
    app = create_app(ArtifactStore(artifacts), Pipeline(tmp_path, artifacts)._exposures_path())
    assert replay_sessions(validation.visible, TestClient(app), concurrency=2) == 0

    report = json.loads(run("analyze"))
    sessions = report["control"]["sessions"] + report["treatment"]["sessions"]
    assert sessions == validation.visible["session_id"].n_unique()
    assert report["split_p_value"] > 0.001
    assert report["decision"] in ("keep_running", "keep_control")  # far from the planned sample
    assert json.loads(run("end-experiment", "--keep-control"))["control"] == "v1_1"


def test_train_and_evaluate_read_the_split_that_was_saved(
    raw_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The halves come from a hash that changes between polars versions, so only `split` may compute them."""
    pipeline = Pipeline(tmp_path / "data", tmp_path / "artifacts")
    pipeline.ingest(raw_path)
    pipeline.split()
    training = pl.read_parquet(tmp_path / "data" / "training_sessions.parquet")
    evaluation = pl.read_parquet(tmp_path / "data" / "evaluation_sessions.parquet")
    assert training.height and evaluation.height
    assert not set(training["session_id"]) & set(evaluation["session_id"])

    def recomputed(*_: object) -> None:
        raise AssertionError("the halves were computed again")

    monkeypatch.setattr("session_recommender.cli.halve_sessions", recomputed)
    for name in ("v1_1", "v2"):
        pipeline.build(CONFIGS / f"{name}.yaml", Scope.VALIDATION)
    pipeline.train("v2")
    report = json.loads(pipeline.evaluate("v2", "v1_1"))
    assert report["sessions"] == evaluation.height


def approve(path: Path) -> None:
    """Made-up data says nothing about which version is better, so the test decides."""
    report = EvaluationReport.model_validate_json(path.read_text())
    path.write_text(report.model_copy(update={"approved": True}).model_dump_json())


def test_the_configurations_are_the_versions_of_the_study() -> None:
    v1_1, v2 = (yaml.safe_load((CONFIGS / f"{name}.yaml").read_text()) for name in ("v1_1", "v2"))
    assert v2["matrices"] == v1_1["matrices"]
