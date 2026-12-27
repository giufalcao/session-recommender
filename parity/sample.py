import json
from pathlib import Path


def sample_sessions(source: Path, target: Path, keep_one_in: int = 100) -> int:
    """Copy whole sessions whose id is a multiple of `keep_one_in`, so the sample is always the same.

    Reads one line at a time: the full file does not fit in memory. Returns the sessions written.
    """
    written = 0
    with source.open() as lines, target.open("w") as sample:
        for line in lines:
            if line.strip() and json.loads(line)["session"] % keep_one_in == 0:
                sample.write(line.rstrip("\n") + "\n")
                written += 1
    return written
