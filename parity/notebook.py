# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # OTTO: does the package reproduce the notebooks?
#
# Generated from `parity/notebook.py`. The `sample` stage compares the functions of the notebooks with those
# of the package on a sample of whole sessions. The `full` stage runs the package commands on the full data.

# %%
import os
import shutil
import subprocess
import sys
from pathlib import Path

import lightgbm
import polars as pl

STAGE = "sample"  # set by parity/push.sh
VERSION = "local"  # commit of the bundle, set by parity/push.sh
INPUT = Path("/kaggle/input")
TEMP = Path("/kaggle/temp")
WORKING = Path("/kaggle/working")

versions = f"Python {sys.version.split()[0]} · polars {pl.__version__} · LightGBM {lightgbm.__version__}"
print(f"stage {STAGE} · {versions}")

# %%
found = sorted(INPUT.rglob("preflight.py"))
assert len(found) == 1, f"expected one bundle of the package, found {found}"
BUNDLE = TEMP / "bundle"
shutil.copytree(found[0].parents[1], BUNDLE, dirs_exist_ok=True)
sys.path.insert(0, str(BUNDLE))
bundled = (BUNDLE / "VERSION").read_text().strip()
assert bundled == VERSION, f"the mounted dataset is from commit {bundled}, not {VERSION}"
print(f"package from commit {VERSION}")

from parity.check import judge, parse_evaluation, parse_sessions  # noqa: E402
from parity.preflight import find_one, require_polars  # noqa: E402
from parity.run import StepFailed, run_step  # noqa: E402
from parity.sample import sample_sessions  # noqa: E402

require_polars(pl.__version__)
wheel = find_one(BUNDLE, "session_recommender-*.whl")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", str(wheel)], check=True)
RAW = find_one(INPUT, "train.jsonl")
os.chdir(BUNDLE)
LOG = WORKING / "steps.jsonl"


def step(name: str, *arguments: str) -> str:
    """Run `python -m ...` as a measured step and print what it wrote, also when it fails."""
    try:
        result = run_step(name, [sys.executable, "-m", *arguments], LOG)
    except StepFailed as failed:
        print(failed.result.output)
        raise
    print(result.output)
    print(f"{name}: {result.seconds:,.0f} s, peak of {result.peak_gb:.1f} GB")
    return result.output


# %%
if STAGE == "sample":
    sample = TEMP / "sample.jsonl"
    print(f"{sample_sessions(RAW, sample):,} sessions in the sample")
    os.environ["PARITY_RAW_PATH"] = str(sample)
    step("parity_tests", "pytest", "tests/test_notebook_parity.py", "-v", "-p", "no:cacheprovider")

# %%
if STAGE == "full":

    def command(name: str, *arguments: str) -> str:
        """One command of the package, on the full data."""
        folders = ["--data", str(TEMP / "data"), "--artifacts", str(TEMP / "artifacts")]
        return step(name, "session_recommender.cli", *folders, *arguments)

    command("ingest", "ingest", str(RAW))
    sessions = parse_sessions(command("split", "split"))
    for version in ("v1", "v1_1", "v2"):
        command(f"build_{version}", "build", f"configs/{version}.yaml", "--scope", "validation")
    command("train_v2", "train", "v2")
    first = parse_evaluation(command("evaluate_v1_1", "evaluate", "v1_1", "--reference", "v1"))
    second = parse_evaluation(command("evaluate_v2", "evaluate", "v2", "--reference", "v1_1"))

    verdicts = judge(sessions, first, second)
    (WORKING / "verdicts.json").write_text("[" + ",".join(v.model_dump_json() for v in verdicts) + "]")
    for verdict in verdicts:
        result = "passed" if verdict.passed else "FAILED"
        print(f"{verdict.name}: notebook {verdict.expected} · package {verdict.measured} · {result}")
