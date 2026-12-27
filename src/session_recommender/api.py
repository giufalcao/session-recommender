"""HTTP API: one session in, three lists out. Splits the sessions when an experiment is running."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import polars as pl
from fastapi import FastAPI
from pydantic import Field

from session_recommender.artifacts import ArtifactsLookup
from session_recommender.config import StrictModel
from session_recommender.experiment import Variant, assign_variant
from session_recommender.recommend import recommend
from session_recommender.schema import EVENTS, EventType, Scope
from session_recommender.store import ArtifactStore

type ItemId = Annotated[int, Field(ge=0, lt=2**31)]
type EventTypeName = Literal["click", "cart", "order"]


class SessionEvent(StrictModel):
    item_id: ItemId
    timestamp_s: int = Field(ge=0, lt=2**31)
    event_type: EventTypeName


class RecommendationRequest(StrictModel):
    session_id: int = Field(ge=0, lt=2**63)
    events: list[SessionEvent] = Field(min_length=1, max_length=500)


class RecommendationResponse(StrictModel):
    release: str
    variant: Variant
    clicks: list[int]
    carts: list[int]
    orders: list[int]


class ExposureLog:
    """One JSON line per answer: what the session saw, never what it did before."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = Lock()

    def write(self, **exposure: object) -> None:
        with self._lock, self._path.open("a") as file:
            file.write(json.dumps(exposure) + "\n")


def create_app(store: ArtifactStore, exposures_path: Path) -> FastAPI:
    deployment = store.load_deployment()
    if deployment is None:
        raise RuntimeError("no version was published: run `publish` first")
    releases = {Variant.CONTROL: deployment.control}
    if deployment.treatment is not None:
        releases[Variant.TREATMENT] = deployment.treatment
    lookups = {
        variant: ArtifactsLookup(store.load(release, Scope.FULL)) for variant, release in releases.items()
    }
    exposure_log = ExposureLog(exposures_path)
    app = FastAPI(title="session-recommender")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {variant.value: release for variant, release in releases.items()}

    @app.post("/recommendations")
    def recommendations(request: RecommendationRequest) -> RecommendationResponse:
        variant = Variant.CONTROL
        if deployment.experiment is not None:
            variant = assign_variant(request.session_id, deployment.experiment)
        lists: dict[EventType, list[int]] = {}
        started = time.perf_counter()
        try:
            lists = recommend_one(request.events, lookups[variant])
        finally:
            exposure_log.write(
                session_id=request.session_id,
                variant=variant.value,
                release=releases[variant],
                served_at=datetime.now(UTC).isoformat(),
                latency_ms=(time.perf_counter() - started) * 1000,
                failed=not lists,
                click_items=lists.get(EventType.CLICK, []),
                cart_items=lists.get(EventType.CART, []),
                order_items=lists.get(EventType.ORDER, []),
            )
        return RecommendationResponse(
            release=releases[variant],
            variant=variant,
            clicks=lists[EventType.CLICK],
            carts=lists[EventType.CART],
            orders=lists[EventType.ORDER],
        )

    return app


def recommend_one(events: list[SessionEvent], lookup: ArtifactsLookup) -> dict[EventType, list[int]]:
    """Recommend for one session with the batch code, over the few rows that session needs."""
    session = pl.DataFrame(
        {
            "session_id": [0] * len(events),
            "item_id": [event.item_id for event in events],
            "timestamp_s": [event.timestamp_s for event in events],
            "event_type": [EventType[event.event_type.upper()].value for event in events],
        },
        schema=EVENTS,
    ).sort("timestamp_s", maintain_order=True)
    lists = recommend(session, lookup.select(session["item_id"].to_list()))
    return {
        EventType(event_type): items
        for event_type, items in lists.select("event_type", "recommended_items").iter_rows()
    }
