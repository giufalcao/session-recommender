"""The package gives the same results as the notebooks it came from.

Runs the original functions, read from the notebook sources. Delete this file with the notebooks.
"""

import ast
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from parity.compare import assert_same_neighbors
from session_recommender.artifacts import Artifacts
from session_recommender.candidates import build_candidates, summarize_history
from session_recommender.config import RecommenderConfig, Weighting, load_yaml
from session_recommender.covisitation import build_matrix
from session_recommender.evaluate import count_hits, paired_bootstrap, recall_by_event_type, weighted_recall
from session_recommender.features import FEATURES
from session_recommender.recommend import build_training_features, recommend
from session_recommender.schema import EventType
from tests.conftest import CONFIGS, Validation

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
EVENT_TYPE_NAMES = {EventType.CLICK: "clicks", EventType.CART: "carts", EventType.ORDER: "orders"}
EVENT_COLUMNS = {"session_id": "session", "item_id": "aid", "timestamp_s": "ts", "event_type": "type"}
MATRIX_COLUMNS = {"item_id": "aid_x", "neighbor_id": "aid_y", "weight": "w"}
NOTEBOOK_MATRICES = {
    "clicks": "clicks_decay",
    "carts_orders": "carts_orders",
    "buy_to_buy": "buy2buy",
    "buy_forward": "buy_forward",
}
NOTEBOOK_FEATURES = {
    "is_seen": "in_hist", "clicks": "n_click", "carts": "n_cart", "orders": "n_order",
    "click_score": "w_click", "buy_score": "w_buy", "clicks_votes": "cl_cnt", "clicks_vote_weight": "cl_w",
    "carts_orders_votes": "co_cnt", "carts_orders_vote_weight": "co_w", "buy_to_buy_votes": "b2b_cnt",
    "buy_to_buy_vote_weight": "b2b_w", "buy_forward_votes": "fw_cnt", "buy_forward_vote_weight": "fw_w",
    "last_item_clicks_weight": "last_cl_w", "last_item_carts_orders_weight": "last_co_w",
    "item_clicks": "pop_click", "item_carts": "pop_cart", "item_orders": "pop_order",
    "events_after": "pos_from_end", "seconds_after": "secs_since", "click_neighbor_position": "rank_nb_click",
    "buy_neighbor_position": "rank_nb_buy", "click_rule_position": "rule_rank_click",
    "buy_rule_position": "rule_rank_buy", "session_events": "s_len", "session_items": "s_unique",
    "session_seconds": "s_dur", "session_carts": "s_carts", "session_orders": "s_orders",
}  # fmt: skip


def load_notebook(name: str) -> dict[str, Any]:
    """Functions, imports and literal constants of a notebook, without running its cells."""
    wanted = (ast.Import, ast.ImportFrom, ast.FunctionDef)
    constants = {
        "SEED", "K", "WEIGHTS", "TYPES", "TYPE2ID", "TAIL", "DAY", "HOUR", "TYPE_WEIGHT", "TOPK_MAX",
        "V1_TOPK", "MATRICES", "AID_PARTS", "PAIRS_PER_CHUNK", "N_HIST", "N_NB", "FEATS", "JSON_SCHEMA",
        "TEST_DAYS", "N_CHUNKS", "N_BOOT",
    }  # fmt: skip
    skipped = {"IPython", "matplotlib", "psutil"}
    body = []
    for node in ast.parse((NOTEBOOKS / f"{name}.py").read_text()).body:
        if isinstance(node, ast.Import) and node.names[0].name.split(".")[0] in skipped:
            continue
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in skipped:
            continue
        targets = [t for t in getattr(node, "targets", []) for t in getattr(t, "elts", [t])]
        names = {getattr(target, "id", None) for target in targets}
        if isinstance(node, wanted) or names & constants:
            constants -= names  # later cells reassign some of them for a check
            body.append(node)
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body, []), name, "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def ablations() -> dict[str, Any]:
    notebook = load_notebook("03_ablacoes")
    notebook["session_tail"] = fixed_session_tail
    return notebook


def fixed_session_tail(events: pl.DataFrame, only_buys: bool = False) -> pl.DataFrame:
    """The original drops every session with fewer than 30 events: `pl.len() - 30` wraps around.

    This is the only notebook function the package does not reproduce.
    """
    events = events.filter(pl.col("type") > 0) if only_buys else events
    return events.group_by("session", maintain_order=True).tail(30).select(events.columns)


@pytest.fixture(scope="module")
def ranker_notebook() -> dict[str, Any]:
    return load_notebook("04_ranker")


def to_notebook_lists(table: pl.DataFrame, column: str, new_name: str) -> pl.DataFrame:
    return table.select(
        session="session_id",
        type=pl.col("event_type").replace_strict(EVENT_TYPE_NAMES, return_dtype=pl.String),
        **{new_name: pl.col(column)},
    )


def test_ingest_and_split(
    ranker_notebook: dict[str, Any], raw_path: Path, events: pl.DataFrame, validation: Validation
) -> None:
    original = ranker_notebook["jsonl_to_events"](raw_path)
    assert_frame_equal(events.rename(EVENT_COLUMNS), original)

    past, held_out, _ = ranker_notebook["temporal_split"](original, 7)
    visible, labels, _ = ranker_notebook["truncate_and_label"](held_out, 42)
    assert_frame_equal(validation.past.rename(EVENT_COLUMNS), past, check_row_order=False)
    assert_frame_equal(validation.visible.rename(EVENT_COLUMNS), visible)
    ours = to_notebook_lists(validation.labels, "relevant_items", "gt").with_columns(pl.col("gt").list.sort())
    assert_frame_equal(ours, labels.with_columns(pl.col("gt").list.sort()), check_row_order=False)


@pytest.mark.parametrize(
    ("config_name", "matrix", "notebook_matrix"),
    [("v1", "clicks", "clicks"), *[("v1_1", ours, theirs) for ours, theirs in NOTEBOOK_MATRICES.items()]],
)
def test_matrices(
    ablations: dict[str, Any], validation: Validation, config_name: str, matrix: str, notebook_matrix: str
) -> None:
    config = getattr(load_yaml(CONFIGS / f"{config_name}.yaml", RecommenderConfig).matrices, matrix)
    ours = build_matrix(validation.events, config, neighbors_per_item=40)
    original = ablations["covisitation"](validation.events.rename(EVENT_COLUMNS), notebook_matrix)
    assert ours.height > 100
    ours, original = ours.rename(MATRIX_COLUMNS), original.sort("aid_x", "rank")
    if config.weighting in (Weighting.RECENCY, Weighting.TIME_GAP):  # sums of decimals: rounding decides ties
        assert_same_neighbors(ours, original, limit=40)
    else:
        assert_frame_equal(ours, original)


def notebook_inputs(
    notebook: dict[str, Any], artifacts: Artifacts, validation: Validation
) -> tuple[pl.DataFrame, dict[str, pl.DataFrame], dict[str, int]]:
    matrices = {
        NOTEBOOK_MATRICES[name]: table.rename(MATRIX_COLUMNS)
        for name, table in artifacts.matrices.tables().items()
    }
    return validation.visible.rename(EVENT_COLUMNS), matrices, notebook["V1_TOPK"]


def notebook_rules(notebook: dict[str, Any], artifacts: Artifacts, validation: Validation) -> pl.DataFrame:
    visible, matrices, limits = notebook_inputs(notebook, artifacts, validation)
    pools = notebook["candidate_pools"](visible, notebook["as_rule_mats"](matrices, limits))
    recommendations: pl.DataFrame = notebook["apply_rules"](
        pools, notebook["popular"](visible, 0), notebook["popular"](visible, 2)
    )
    return recommendations


def test_rules(ranker_notebook: dict[str, Any], rules_artifacts: Artifacts, validation: Validation) -> None:
    ours = to_notebook_lists(recommend(validation.visible, rules_artifacts), "recommended_items", "pred")
    original = notebook_rules(ranker_notebook, rules_artifacts, validation)
    assert_frame_equal(ours, original, check_row_order=False)


def test_score(ranker_notebook: dict[str, Any], rules_artifacts: Artifacts, validation: Validation) -> None:
    hits = count_hits(recommend(validation.visible, rules_artifacts), validation.labels)
    original = ranker_notebook["recall_at_k"](
        notebook_rules(ranker_notebook, rules_artifacts, validation),
        to_notebook_lists(validation.labels, "relevant_items", "gt"),
    )
    assert weighted_recall(hits) == pytest.approx(original["score"])
    for event_type, recall in recall_by_event_type(hits).items():
        assert recall == pytest.approx(original[EVENT_TYPE_NAMES[event_type]])


def test_bootstrap(ablations: dict[str, Any], rules_artifacts: Artifacts, validation: Validation) -> None:
    rules = count_hits(recommend(validation.visible, rules_artifacts), validation.labels)
    history = summarize_history(validation.visible)
    only_seen = build_candidates(history, rules_artifacts.matrices).select(
        "session_id", recommended_items=pl.col("history").list.head(20)
    )
    lists = [only_seen.with_columns(event_type=pl.lit(t.value, dtype=pl.UInt8)) for t in EventType]
    seen = count_hits(pl.concat(lists), validation.labels)

    names = ablations
    names["type_idx"] = rules["event_type"].to_numpy()
    names["sess_idx"] = rules["session_id"].rank("dense").cast(pl.Int64).to_numpy() - 1
    names["denom"] = rules["possible_hits"].to_numpy().astype(np.float64)
    names["TYPE_W"] = np.array([0.1, 0.3, 0.6])
    names["HITS"] = {"new": rules["hits"].to_numpy(), "old": seen["hits"].to_numpy()}
    gain, low, high = names["paired_bootstrap"]("new", "old", 200)
    ours = paired_bootstrap(rules, seen)
    assert (ours.gain, ours.ci_low, ours.ci_high) == pytest.approx((gain, low, high))
    assert gain != 0


def test_features(
    ranker_notebook: dict[str, Any], ranker_artifacts: Artifacts, validation: Validation
) -> None:
    visible, matrices, _ = notebook_inputs(ranker_notebook, ranker_artifacts, validation)
    rules = notebook_rules(ranker_notebook, ranker_artifacts, validation)
    popularity = visible.group_by("aid").agg(
        pop_click=(pl.col("type") == 0).sum(),
        pop_cart=(pl.col("type") == 1).sum(),
        pop_order=(pl.col("type") == 2).sum(),
    )
    original = ranker_notebook["build_features"](
        visible, matrices, ranker_notebook["rule_ranks"](rules), popularity
    )
    ours = build_training_features(validation.visible, ranker_artifacts)
    assert set(NOTEBOOK_FEATURES) == set(FEATURES)
    renamed = ours.rename({"session_id": "session", "item_id": "aid", **NOTEBOOK_FEATURES})
    assert_frame_equal(renamed, original, check_row_order=False, check_column_order=False)
