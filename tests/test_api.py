import json
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from session_recommender.api import SessionEvent, create_app, recommend_one
from session_recommender.artifacts import Artifacts, ArtifactsLookup
from session_recommender.recommend import recommend
from session_recommender.schema import LIST_LENGTH, EventType, Scope
from session_recommender.store import ArtifactStore, Deployment
from tests.conftest import Validation


def to_request_events(session: pl.DataFrame) -> list[SessionEvent]:
    return [
        SessionEvent.model_validate(
            {
                "item_id": item_id,
                "timestamp_s": timestamp_s,
                "event_type": EventType(event_type).name.lower(),
            }
        )
        for item_id, timestamp_s, event_type in session.select(
            "item_id", "timestamp_s", "event_type"
        ).iter_rows()
    ]


@pytest.mark.parametrize("fixture", ["rules_artifacts", "ranker_artifacts"])
def test_the_api_gives_the_same_lists_as_the_batch(
    fixture: str, validation: Validation, request: pytest.FixtureRequest
) -> None:
    artifacts: Artifacts = request.getfixturevalue(fixture)
    batch = {
        (session_id, event_type): items
        for session_id, event_type, items in recommend(validation.visible, artifacts).iter_rows()
    }
    lookup = ArtifactsLookup(artifacts)
    sessions = validation.visible.partition_by("session_id", maintain_order=True)[:60]
    for session in sessions:
        lists = recommend_one(to_request_events(session), lookup)
        for event_type in EventType:
            assert lists[event_type] == batch[session["session_id"][0], event_type]


@pytest.fixture
def client(tmp_path: Path, rules_artifacts: Artifacts) -> TestClient:
    store = ArtifactStore(tmp_path)
    store.save(rules_artifacts, Scope.FULL)
    (tmp_path / "deployment.json").write_text(Deployment(control="v1_1").model_dump_json())
    return TestClient(create_app(store, tmp_path / "exposures.jsonl"), raise_server_exceptions=False)


def test_an_answer_has_full_lists_and_is_logged(client: TestClient, tmp_path: Path) -> None:
    event = {"item_id": 5, "timestamp_s": 1_660_000_000, "event_type": "click"}
    answer = client.post("/recommendations", json={"session_id": 7, "events": [event]}).json()
    assert (answer["release"], answer["variant"]) == ("v1_1", "control")
    for name in ("clicks", "carts", "orders"):
        assert len(set(answer[name])) == LIST_LENGTH
    exposure = json.loads((tmp_path / "exposures.jsonl").read_text())
    assert (exposure["session_id"], exposure["failed"]) == (7, False)
    assert exposure["order_items"] == answer["orders"]


def test_an_unknown_item_still_gets_popular_items(client: TestClient) -> None:
    event = {"item_id": 2_000_000_000, "timestamp_s": 1_660_000_000, "event_type": "click"}
    answer = client.post("/recommendations", json={"session_id": 7, "events": [event]})
    assert len(answer.json()["clicks"]) == LIST_LENGTH


@pytest.mark.parametrize(
    "event",
    [
        {"item_id": -1, "timestamp_s": 1, "event_type": "click"},
        {"item_id": 1, "timestamp_s": 1, "event_type": "view"},
        {"item_id": 1, "timestamp_s": 1, "event_type": "click", "extra": 1},
    ],
)
def test_bad_requests_are_refused(client: TestClient, event: dict[str, object]) -> None:
    assert client.post("/recommendations", json={"session_id": 7, "events": [event]}).status_code == 422


def test_a_failure_is_logged(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        raise RuntimeError

    monkeypatch.setattr("session_recommender.api.recommend_one", fail)
    event = {"item_id": 5, "timestamp_s": 1, "event_type": "click"}
    assert client.post("/recommendations", json={"session_id": 7, "events": [event]}).status_code == 500
    assert json.loads((tmp_path / "exposures.jsonl").read_text())["failed"] is True
