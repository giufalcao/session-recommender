"""Checks that stop the run before it spends time on the wrong inputs."""

from pathlib import Path

NOTEBOOK_POLARS = "1.35.2"  # the version printed by the executed notebooks


def find_one(root: Path, name: str) -> Path:
    found = sorted(path for path in root.rglob(name) if path.is_file())
    if len(found) != 1:
        raise RuntimeError(f"expected one {name} under {root}, found {len(found)}: {found}")
    return found[0]


def require_polars(version: str) -> None:
    """The halves of the validation sessions use a polars hash, which changes between versions."""
    if version != NOTEBOOK_POLARS:
        raise RuntimeError(f"polars {version} splits sessions differently from {NOTEBOOK_POLARS}")
