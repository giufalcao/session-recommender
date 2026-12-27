import json
import sys
from pathlib import Path

import polars as pl
import pytest

from parity.check import Evaluation, judge, parse_evaluation, parse_sessions
from parity.compare import assert_same_neighbors
from parity.preflight import find_one, require_polars
from parity.run import StepFailed, run_step
from parity.sample import sample_sessions


def test_sample_keeps_whole_sessions_by_id(tmp_path: Path) -> None:
    source = tmp_path / "in.jsonl"
    source.write_text('{"session":0,"events":[]}\n{"session":1,"events":[]}\n\n{"session":200,"events":[]}')
    target = tmp_path / "out.jsonl"
    assert sample_sessions(source, target) == 2
    assert [json.loads(line)["session"] for line in target.read_text().splitlines()] == [0, 200]


def test_judge_passes_the_notebook_numbers() -> None:
    first = Evaluation(sessions=1_783_737, reference_score=0.56381, candidate_score=0.56704)
    second = Evaluation(sessions=891_524, reference_score=0.56776, candidate_score=0.5758)
    verdicts = judge(1_783_737, first, second)
    assert len(verdicts) == 6 and all(v.passed for v in verdicts)


def test_judge_fails_outside_the_rule() -> None:
    first = Evaluation(sessions=1_783_737, reference_score=0.5637, candidate_score=0.5670)
    second = Evaluation(sessions=891_523, reference_score=0.5678, candidate_score=0.5760)
    failed = {v.name for v in judge(1_783_737, first, second) if not v.passed}
    assert failed == {"v1", "evaluation_sessions", "v2"}


def test_unexpected_output_is_an_error() -> None:
    with pytest.raises(ValueError):
        parse_sessions("")
    with pytest.raises(ValueError):
        parse_evaluation("{}")


def test_parse_sessions_reads_the_cli_message() -> None:
    assert parse_sessions("1,783,737 validation sessions\n") == 1_783_737


def test_parse_evaluation_reads_the_cli_report() -> None:
    report = '{"reference": "v1", "sessions": 10, "candidate_score": 0.5, "reference_score": 0.4}\n'
    assert parse_evaluation(report) == Evaluation(sessions=10, candidate_score=0.5, reference_score=0.4)


def test_run_step_records_time_memory_and_output(tmp_path: Path) -> None:
    log = tmp_path / "steps.jsonl"
    result = run_step("hello", [sys.executable, "-c", "print('ok')"], log)
    assert result.returncode == 0 and result.output.strip() == "ok" and 0 < result.peak_gb < 1
    assert json.loads(log.read_text())["name"] == "hello"


def test_killed_step_is_recorded_and_stops(tmp_path: Path) -> None:
    log = tmp_path / "steps.jsonl"
    kill = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    with pytest.raises(StepFailed):
        run_step("oom", [sys.executable, "-c", kill], log)
    assert json.loads(log.read_text())["returncode"] == -9


def test_find_one_needs_exactly_one_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="found 0"):
        find_one(tmp_path, "train.jsonl")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "train.jsonl").touch()
    assert find_one(tmp_path, "train.jsonl") == tmp_path / "a" / "train.jsonl"
    (tmp_path / "train.jsonl").touch()
    with pytest.raises(RuntimeError, match="found 2"):
        find_one(tmp_path, "train.jsonl")


def test_another_polars_version_stops_the_run() -> None:
    require_polars("1.35.2")
    with pytest.raises(RuntimeError, match=r"1\.36\.0"):
        require_polars("1.36.0")


def neighbors(*rows: tuple[int, int, float]) -> pl.DataFrame:
    """Rows of (item, neighbor, weight), already in rank order."""
    table = pl.DataFrame(rows, schema=["aid_x", "aid_y", "w"], orient="row")
    return table.with_columns(pl.col("w").cast(pl.Float32), rank=pl.int_range(pl.len()).over("aid_x"))


def test_neighbors_may_differ_only_between_tied_weights() -> None:
    ours = neighbors((1, 10, 2.0), (1, 11, 1.0000001), (1, 12, 1.0))
    assert_same_neighbors(ours, neighbors((1, 10, 2.0), (1, 12, 1.0000001), (1, 11, 1.0)), limit=3)
    # a tie at the cut: each side keeps another of the equal neighbors
    assert_same_neighbors(ours, neighbors((1, 10, 2.0), (1, 11, 1.0000001), (1, 99, 1.0)), limit=3)


@pytest.mark.parametrize(
    "original",
    [
        neighbors((1, 10, 2.5), (1, 11, 1.5), (1, 12, 1.0)),  # another weight
        neighbors((1, 99, 2.0), (1, 11, 1.5), (1, 12, 1.0)),  # another neighbor above the cut
        neighbors((1, 11, 2.0), (1, 10, 1.5), (1, 12, 1.0)),  # the same pairs with their weights exchanged
    ],
)
def test_neighbors_that_really_differ_fail(original: pl.DataFrame) -> None:
    with pytest.raises(AssertionError):
        assert_same_neighbors(neighbors((1, 10, 2.0), (1, 11, 1.5), (1, 12, 1.0)), original, limit=3)


def test_a_list_that_is_not_full_has_no_cut_to_tie_at() -> None:
    ours = neighbors((1, 10, 1.0), (1, 11, 1.0), (1, 12, 1.0))
    with pytest.raises(AssertionError):
        assert_same_neighbors(ours, neighbors((1, 97, 1.0), (1, 98, 1.0), (1, 99, 1.0)), limit=40)
