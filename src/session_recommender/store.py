"""Artifacts, reports and the versions in use, on disk. Nothing is ever left half written."""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import lightgbm as lgb
import polars as pl

from session_recommender.artifacts import Artifacts
from session_recommender.config import ExperimentConfig, RecommenderConfig, StrictModel
from session_recommender.covisitation import Matrices
from session_recommender.ranker import RankerModels
from session_recommender.schema import ITEM_POPULARITY, MATRIX, EventType, Scope, validate_table


class EvaluationReport(StrictModel):
    """The offline result that allows a version to be published."""

    candidate: RecommenderConfig
    reference: str
    sessions: int
    candidate_score: float
    reference_score: float
    gain: float
    ci_low: float
    ci_high: float
    approved: bool
    model_fingerprint: str | None = None  # None: the version has no ranker


def model_fingerprint(models: RankerModels | None) -> str | None:
    """Identifies the ranker that was evaluated, so that no other one is published in its place."""
    if not models:
        return None
    digest = hashlib.sha256()
    for event_type in EventType:
        digest.update(models[event_type].model_to_string().encode())
    return digest.hexdigest()


class Deployment(StrictModel):
    """What the API serves. With an experiment, the treatment gets part of the sessions."""

    control: str
    treatment: str | None = None
    experiment: ExperimentConfig | None = None


class PublishError(Exception):
    """The version is not allowed to go live."""


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def save(self, artifacts: Artifacts, scope: Scope) -> None:
        with _replace_directory(self._directory(artifacts.config.name, scope)) as directory:
            (directory / "config.json").write_text(artifacts.config.model_dump_json(indent=2))
            for name, table in artifacts.matrices.tables().items():
                table.write_parquet(directory / f"{name}.parquet")
            artifacts.item_popularity.write_parquet(directory / "item_popularity.parquet")
            popular = {"clicks": artifacts.popular_clicks, "orders": artifacts.popular_orders}
            (directory / "popular_items.json").write_text(json.dumps(popular))
            for event_type, model in (artifacts.ranker_models or {}).items():
                model.save_model(directory / f"ranker_{event_type.name.lower()}.txt")

    def load(self, name: str, scope: Scope) -> Artifacts:
        directory = self._directory(name, scope)
        if not directory.exists():
            raise FileNotFoundError(f"no {scope} artifacts for {name}: run `build` first")
        popular = json.loads((directory / "popular_items.json").read_text())
        return Artifacts(
            config=RecommenderConfig.model_validate_json((directory / "config.json").read_text()),
            matrices=_load_matrices(directory),
            item_popularity=validate_table(
                pl.read_parquet(directory / "item_popularity.parquet"), ITEM_POPULARITY, "item popularity"
            ),
            popular_clicks=popular["clicks"],
            popular_orders=popular["orders"],
            ranker_models=_load_models(directory),
        )

    def save_report(self, report: EvaluationReport) -> None:
        _write_text(self._report_path(report.candidate.name), report.model_dump_json(indent=2))

    def load_deployment(self) -> Deployment | None:
        path = self._root / "deployment.json"
        return Deployment.model_validate_json(path.read_text()) if path.exists() else None

    def publish(self, name: str, experiment: ExperimentConfig | None = None) -> Deployment:
        """Put an approved version live: alone if it is the first, or as the treatment of an experiment."""
        self._check_can_publish(name)
        current = self.load_deployment()
        if current is None:
            return self._deploy(Deployment(control=name))
        if experiment is None:
            raise PublishError(f"{current.control} is live: a new version needs an experiment")
        if current.treatment is not None:
            raise PublishError(f"{current.treatment} is still being tested")
        reference = self._load_report(name).reference
        if reference != current.control:
            raise PublishError(f"{name} was evaluated against {reference}, but {current.control} is live")
        return self._deploy(Deployment(control=current.control, treatment=name, experiment=experiment))

    def end_experiment(self, adopt: bool) -> Deployment:
        """Send every session to the treatment (adopt) or back to the control."""
        current = self.load_deployment()
        if current is None or current.treatment is None:
            raise PublishError("there is no experiment running")
        return self._deploy(Deployment(control=current.treatment if adopt else current.control))

    def _check_can_publish(self, name: str) -> None:
        report = self._load_report(name)
        if not report.approved:
            raise PublishError(f"{name} did not beat {report.reference} in the offline evaluation")
        artifacts = self.load(name, Scope.FULL)
        if artifacts.config != report.candidate:
            raise PublishError(f"the configuration of {name} changed after the evaluation")
        if model_fingerprint(artifacts.ranker_models) != report.model_fingerprint:
            raise PublishError(f"the model of {name} changed after the evaluation")

    def _load_report(self, name: str) -> EvaluationReport:
        path = self._report_path(name)
        if not path.exists():
            raise PublishError(f"{name} has no offline evaluation")
        return EvaluationReport.model_validate_json(path.read_text())

    def _deploy(self, deployment: Deployment) -> Deployment:
        _write_text(self._root / "deployment.json", deployment.model_dump_json(indent=2))
        return deployment

    def _directory(self, name: str, scope: Scope) -> Path:
        return self._root / name / scope

    def _report_path(self, name: str) -> Path:
        return self._root / name / "evaluation.json"


def write_table(table: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    table.write_parquet(unfinished)
    unfinished.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(text)
    unfinished.replace(path)


@contextmanager
def _replace_directory(target: Path) -> Iterator[Path]:
    """Write to a temporary directory and move it into place only if everything worked."""
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = Path(tempfile.mkdtemp(dir=target.parent, prefix=".unfinished-"))
    try:
        yield unfinished
        if target.exists():
            shutil.rmtree(target)
        unfinished.rename(target)
    finally:
        shutil.rmtree(unfinished, ignore_errors=True)


def _load_matrices(directory: Path) -> Matrices:
    def load(name: str) -> pl.DataFrame:
        return validate_table(pl.read_parquet(directory / f"{name}.parquet"), MATRIX, name)

    return Matrices(
        clicks=load("clicks"),
        carts_orders=load("carts_orders"),
        buy_to_buy=load("buy_to_buy"),
        buy_forward=load("buy_forward") if (directory / "buy_forward.parquet").exists() else None,
    )


def _load_models(directory: Path) -> RankerModels | None:
    paths = {event_type: directory / f"ranker_{event_type.name.lower()}.txt" for event_type in EventType}
    if not all(path.exists() for path in paths.values()):
        return None
    return {event_type: lgb.Booster(model_file=path) for event_type, path in paths.items()}
