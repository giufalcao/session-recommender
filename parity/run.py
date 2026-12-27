"""Run one pipeline step in its own process and record how long it took and how much memory it used."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class StepResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    returncode: int
    seconds: float
    peak_gb: float
    output: str


class StepFailed(RuntimeError):
    def __init__(self, result: StepResult) -> None:
        code, peak = result.returncode, result.peak_gb
        super().__init__(f"{result.name} failed with {code} after peaking at {peak} GB")
        self.result = result


def run_step(name: str, command: list[str], log: Path) -> StepResult:
    """Append the result to `log`, then raise if the step failed. Errors printed by the step pass through."""
    started = time.monotonic()
    with tempfile.TemporaryFile("w+") as captured:  # a pipe would fill up and block the step
        process = subprocess.Popen(command, stdout=captured)
        _, status, usage = os.wait4(process.pid, 0)  # memory of this step only
        process.returncode = os.waitstatus_to_exitcode(status)
        captured.seek(0)
        output = captured.read()
    bytes_per_unit = 1 if sys.platform == "darwin" else 1024
    result = StepResult(
        name=name,
        returncode=process.returncode,
        seconds=round(time.monotonic() - started, 1),
        peak_gb=round(usage.ru_maxrss * bytes_per_unit / 1e9, 3),
        output=output,
    )
    with log.open("a") as records:
        records.write(result.model_dump_json() + "\n")
    if result.returncode != 0:
        raise StepFailed(result)
    return result
