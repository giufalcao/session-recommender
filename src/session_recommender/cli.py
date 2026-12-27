"""One command per pipeline step. Each one reads files, calls the package and writes files."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import httpx
import polars as pl
import uvicorn

from session_recommender.api import create_app
from session_recommender.artifacts import Artifacts, build_artifacts
from session_recommender.config import ExperimentConfig, RecommenderConfig, load_yaml
from session_recommender.evaluate import count_hits, paired_bootstrap, weighted_recall
from session_recommender.experiment import EXPOSURES, analyze_experiment, required_sessions_per_variant
from session_recommender.ingest import check_events, read_events
from session_recommender.ranker import train_ranker
from session_recommender.recommend import build_training_features, in_chunks, recommend
from session_recommender.replay import replay_sessions
from session_recommender.schema import EVENTS, LABELS, Scope, validate_table
from session_recommender.split import (
    halve_sessions,
    select_recent_sessions,
    select_training_sessions,
    split_by_time,
    truncate_sessions,
)
from session_recommender.store import (
    ArtifactStore,
    EvaluationReport,
    PublishError,
    model_fingerprint,
    write_table,
)


class Pipeline:
    def __init__(self, data: Path, artifacts: Path) -> None:
        self._data = data
        self._store = ArtifactStore(artifacts)
        self._exposures = artifacts / "experiments"

    def ingest(self, source: Path) -> str:
        events = read_events(source)
        check_events(events)
        write_table(events, self._data / "events.parquet")
        return f"{events.height:,} events"

    def split(self) -> str:
        past, held_out = split_by_time(self._read("events"))
        visible, labels = truncate_sessions(held_out)
        # The halves are saved because their hash changes between polars versions.
        training_ids, evaluation_ids = halve_sessions(visible)
        tables = {
            "past": past,
            "visible": visible,
            "labels": labels,
            "training_sessions": training_ids,
            "evaluation_sessions": evaluation_ids,
        }
        for name, table in tables.items():
            write_table(table, self._data / f"{name}.parquet")
        return f"{visible['session_id'].n_unique():,} validation sessions"

    def build(self, config_path: Path, scope: Scope) -> str:
        config = load_yaml(config_path, RecommenderConfig)
        if scope is Scope.VALIDATION:
            recent = self._read("visible")
            events = pl.concat([self._read("past"), recent])
        else:
            events = self._read("events")
            recent = select_recent_sessions(events)
        artifacts = build_artifacts(events, recent, config)
        if scope is Scope.FULL and config.ranker is not None:
            trained = self._load_trained(config.name)
            artifacts = replace(artifacts, ranker_models=trained.ranker_models)
        self._store.save(artifacts, scope)
        return f"{config.name}, {scope}"

    def train(self, name: str) -> str:
        artifacts = self._store.load(name, Scope.VALIDATION)
        ranker = artifacts.config.ranker
        if ranker is None:
            raise ValueError(f"{name} has no ranker to train")
        visible, labels = self._read("visible"), self._read_labels()
        training_ids = self._read_session_ids("training_sessions")
        sampled = select_training_sessions(training_ids, labels, ranker.click_training_sessions)
        sessions = visible.join(sampled, on="session_id", how="semi", maintain_order="left")
        features = in_chunks(sessions, partial(build_training_features, artifacts=artifacts))
        models = train_ranker(features, labels, ranker)
        self._store.save(replace(artifacts, ranker_models=models), Scope.VALIDATION)
        trees = {event_type.name.lower(): model.best_iteration for event_type, model in models.items()}
        return f"{name}, trees: {trees}"

    def evaluate(self, candidate_name: str, reference_name: str) -> str:
        candidate = self._load_trained(candidate_name)
        reference = self._load_trained(reference_name)
        visible, labels = self._read("visible"), self._read_labels()
        if candidate.ranker_models or reference.ranker_models:
            # The other half trained the ranker.
            evaluation_ids = self._read_session_ids("evaluation_sessions")
            visible = visible.join(evaluation_ids, on="session_id", how="semi", maintain_order="left")
            labels = labels.join(evaluation_ids, on="session_id", how="semi", maintain_order="left")
        candidate_hits, reference_hits = (
            count_hits(in_chunks(visible, partial(recommend, artifacts=artifacts)), labels)
            for artifacts in (candidate, reference)
        )
        gain = paired_bootstrap(candidate_hits, reference_hits)
        report = EvaluationReport(
            candidate=candidate.config,
            reference=reference_name,
            sessions=visible["session_id"].n_unique(),
            candidate_score=weighted_recall(candidate_hits),
            reference_score=weighted_recall(reference_hits),
            gain=gain.gain,
            ci_low=gain.ci_low,
            ci_high=gain.ci_high,
            approved=gain.is_positive,
            model_fingerprint=model_fingerprint(candidate.ranker_models),
        )
        self._store.save_report(report)
        return report.model_dump_json(indent=2, exclude={"candidate"})

    def publish(self, name: str, experiment_path: Path | None) -> str:
        experiment = load_yaml(experiment_path, ExperimentConfig) if experiment_path else None
        return self._store.publish(name, experiment).model_dump_json(indent=2)

    def serve(self, host: str, port: int) -> str:
        uvicorn.run(create_app(self._store, self._exposures_path()), host=host, port=port)
        return "stopped"

    def replay(self, url: str, sessions: int, concurrency: int) -> str:
        visible = self._read("visible")
        evaluation_ids = self._read_session_ids("evaluation_sessions")
        selected = visible.join(
            evaluation_ids.head(sessions), on="session_id", how="semi", maintain_order="left"
        )
        with httpx.Client(base_url=url, timeout=30) as client:
            failed = replay_sessions(selected, client, concurrency)
        return f"{selected['session_id'].n_unique():,} sessions sent, {failed:,} failed"

    def analyze(self) -> str:
        """Compare the variants with the held-out labels as the outcome."""
        deployment = self._store.load_deployment()
        if deployment is None or deployment.experiment is None:
            raise PublishError("there is no experiment running")
        exposures = pl.read_ndjson(self._exposures_path(), schema=EXPOSURES)
        popularity = self._store.load(deployment.control, Scope.FULL).item_popularity
        report = analyze_experiment(exposures, self._read_labels(), popularity, deployment.experiment)
        path = self._exposures / deployment.experiment.name / "report.json"
        path.write_text(report.model_dump_json(indent=2))
        return report.model_dump_json(indent=2)

    def end_experiment(self, adopt: bool) -> str:
        return self._store.end_experiment(adopt).model_dump_json(indent=2)

    def _load_trained(self, name: str) -> Artifacts:
        artifacts = self._store.load(name, Scope.VALIDATION)
        if artifacts.config.ranker is not None and artifacts.ranker_models is None:
            raise ValueError(f"{name} has a ranker that was not trained: run `train` first")
        return artifacts

    def _exposures_path(self) -> Path:
        deployment = self._store.load_deployment()
        experiment = deployment.experiment if deployment else None
        return self._exposures / (experiment.name if experiment else "none") / "exposures.jsonl"

    def _read(self, name: str) -> pl.DataFrame:
        return validate_table(pl.read_parquet(self._data / f"{name}.parquet"), EVENTS, name)

    def _read_session_ids(self, name: str) -> pl.DataFrame:
        return pl.read_parquet(self._data / f"{name}.parquet")

    def _read_labels(self) -> pl.DataFrame:
        return validate_table(pl.read_parquet(self._data / "labels.parquet"), LABELS, "labels")


def main(arguments: Sequence[str] | None = None) -> None:
    options = _parse(arguments)
    pipeline = Pipeline(options.data, options.artifacts)
    match options.command:
        case "ingest":
            result = pipeline.ingest(options.source)
        case "split":
            result = pipeline.split()
        case "build":
            result = pipeline.build(options.config, options.scope)
        case "train":
            result = pipeline.train(options.name)
        case "evaluate":
            result = pipeline.evaluate(options.name, options.reference)
        case "publish":
            result = pipeline.publish(options.name, options.experiment)
        case "serve":
            result = pipeline.serve(options.host, options.port)
        case "replay":
            result = pipeline.replay(options.url, options.sessions, options.concurrency)
        case "sample-size":
            sessions = required_sessions_per_variant(options.control_rate, options.relative_gain)
            result = f"{sessions:,} sessions per variant"
        case "analyze":
            result = pipeline.analyze()
        case "end-experiment":
            result = pipeline.end_experiment(options.adopt)
    print(result)


def _parse(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="session-recommender", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="raw JSON Lines to a checked events table")
    ingest.add_argument("source", type=Path)
    commands.add_parser("split", help="hold out the last week and label it")
    build = commands.add_parser("build", help="build the artifacts of one configuration")
    build.add_argument("config", type=Path)
    build.add_argument("--scope", type=Scope, choices=list(Scope), required=True)
    train = commands.add_parser("train", help="train the ranker of a version that has one")
    train.add_argument("name")
    evaluate = commands.add_parser("evaluate", help="compare a version with a reference, offline")
    evaluate.add_argument("name")
    evaluate.add_argument("--reference", required=True)
    publish = commands.add_parser("publish", help="put an approved version live")
    publish.add_argument("name")
    publish.add_argument("--experiment", type=Path, help="A/B test configuration")
    serve = commands.add_parser("serve", help="start the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    replay = commands.add_parser("replay", help="send held-out sessions to the API")
    replay.add_argument("--url", default="http://127.0.0.1:8000")
    replay.add_argument("--sessions", type=int, default=1000)
    replay.add_argument("--concurrency", type=int, default=4)
    size = commands.add_parser("sample-size", help="sessions an A/B test needs")
    size.add_argument("--control-rate", type=float, required=True)
    size.add_argument("--relative-gain", type=float, required=True)
    commands.add_parser("analyze", help="analyze the running A/B test")
    end = commands.add_parser("end-experiment", help="send every session to one version")
    choice = end.add_mutually_exclusive_group(required=True)
    choice.add_argument("--adopt", action="store_true", help="the treatment replaces the control")
    choice.add_argument("--keep-control", dest="adopt", action="store_false")
    return parser.parse_args(arguments)


if __name__ == "__main__":
    main()
