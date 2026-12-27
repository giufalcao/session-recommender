"""The parity rule, written before the run: what the package must reproduce from the notebooks."""

import re

from pydantic import BaseModel, ConfigDict


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Target(_Frozen):
    name: str
    expected: float
    tolerance: float | None = None  # None: equal when both are rounded to 4 places


class Verdict(_Frozen):
    name: str
    expected: float
    measured: float
    passed: bool


class Evaluation(_Frozen):
    """The part of the `evaluate` report that the rule reads."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    sessions: int
    candidate_score: float
    reference_score: float


TARGETS = (
    Target(name="validation_sessions", expected=1_783_737),
    Target(name="evaluation_sessions", expected=891_524),
    Target(name="v1", expected=0.5638),
    Target(name="v1_1", expected=0.5670),
    Target(name="v1_1_evaluation_half", expected=0.5678),
    Target(name="v2", expected=0.5754, tolerance=0.0005),  # ranker training may vary
)


def parse_sessions(split_output: str) -> int:
    found = re.search(r"^([\d,]+) validation sessions$", split_output, re.MULTILINE)
    if found is None:
        raise ValueError(f"`split` did not report its sessions: {split_output!r}")
    return int(found.group(1).replace(",", ""))


def parse_evaluation(evaluate_output: str) -> Evaluation:
    return Evaluation.model_validate_json(evaluate_output)


def judge(validation_sessions: int, v1_1_vs_v1: Evaluation, v2_vs_v1_1: Evaluation) -> list[Verdict]:
    measured = {
        "validation_sessions": validation_sessions,
        "evaluation_sessions": v2_vs_v1_1.sessions,
        "v1": v1_1_vs_v1.reference_score,
        "v1_1": v1_1_vs_v1.candidate_score,
        "v1_1_evaluation_half": v2_vs_v1_1.reference_score,
        "v2": v2_vs_v1_1.candidate_score,
    }
    return [_verdict(target, measured[target.name]) for target in TARGETS]


def _verdict(target: Target, measured: float) -> Verdict:
    if target.tolerance is None:
        passed = round(measured, 4) == target.expected
    else:
        passed = abs(measured - target.expected) <= target.tolerance + 1e-9
    return Verdict(name=target.name, expected=target.expected, measured=measured, passed=passed)
