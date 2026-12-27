"""The whole pipeline by its commands, up to the decision of an A/B test."""

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from session_recommender.api import create_app
from session_recommender.cli import Pipeline, main
from session_recommender.replay import replay_sessions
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


def approve(path: Path) -> None:
    """Made-up data says nothing about which version is better, so the test decides."""
    report = EvaluationReport.model_validate_json(path.read_text())
    path.write_text(report.model_copy(update={"approved": True}).model_dump_json())


def test_the_configurations_are_the_versions_of_the_study() -> None:
    v1_1, v2 = (yaml.safe_load((CONFIGS / f"{name}.yaml").read_text()) for name in ("v1_1", "v2"))
    assert v2["matrices"] == v1_1["matrices"]
