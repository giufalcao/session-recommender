"""Simulated traffic: send held-out sessions to the API as if they were visits.

It proves that the split, the log and the analysis work. It cannot measure an effect on sales: these
people never saw our lists.
"""

from concurrent.futures import ThreadPoolExecutor

import httpx
import polars as pl

from session_recommender.schema import EventType


def replay_sessions(sessions: pl.DataFrame, client: httpx.Client, concurrency: int) -> int:
    """Send one request per session and return how many failed."""

    def send(session: pl.DataFrame) -> bool:
        payload = {
            "session_id": session["session_id"][0],
            "events": [
                {
                    "item_id": item_id,
                    "timestamp_s": timestamp_s,
                    "event_type": EventType(event_type).name.lower(),
                }
                for item_id, timestamp_s, event_type in session.select(
                    "item_id", "timestamp_s", "event_type"
                ).iter_rows()
            ],
        }
        try:
            return client.post("/recommendations", json=payload).is_success
        except httpx.HTTPError:
            return False

    with ThreadPoolExecutor(concurrency) as pool:
        answers = list(pool.map(send, sessions.partition_by("session_id", maintain_order=True)))
    return answers.count(False)
