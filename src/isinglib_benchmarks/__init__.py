from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any

from isinglib import Problem
from isinglib.io import npz

__all__ = ("__version__", "info", "list_families", "list_instances", "load")

__version__ = version("isinglib-benchmarks")

_DATA = Path(__file__).parent / "data"
_INDEX = "index.json"


def load(family: str, instance: str, *, root: str | Path | None = None) -> Problem:
    """Load a benchmark instance.

    Args:
        family: Benchmark family, e.g. `"biqmac"`.
        instance: Instance path within the family, e.g. `"rudy/pm1s_80.0"`.
        root: Data tree to read from; defaults to the shipped data.
    """
    path = _family_dir(family, root) / f"{_relative(instance, 'instance')}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no instance {instance!r} in family {family!r}; see list_instances({family!r}).")
    return npz.read(path)


def list_families(*, root: str | Path | None = None) -> list[str]:
    """Return the benchmark families present, sorted."""
    return sorted(entry.name for entry in _root(root).iterdir() if entry.is_dir())


def list_instances(family: str, *, root: str | Path | None = None) -> list[str]:
    """Return the instances of a family, sorted, as the paths `load` takes."""
    family_dir = _family_dir(family, root)
    return sorted(path.relative_to(family_dir).with_suffix("").as_posix() for path in family_dir.rglob("*.npz"))


def info(family: str, instance: str, *, root: str | Path | None = None) -> dict[str, Any] | None:
    """Return an instance's metadata from `index.json`, or None if it has none.

    Args:
        family: Benchmark family, e.g. `"biqmac"`.
        instance: Instance path within the family, e.g. `"rudy/pm1s_80.0"`.
        root: Data tree to read from; defaults to the shipped data.
    """
    index_path = _root(root) / _INDEX
    if not index_path.is_file():
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    return index.get(family, {}).get(_relative(instance, "instance").as_posix())


def _root(root: str | Path | None) -> Path:
    return _DATA if root is None else Path(root)


def _family_dir(family: str, root: str | Path | None) -> Path:
    name = _relative(family, "family")
    if len(name.parts) != 1:
        raise ValueError(f"family must be a single name, got {family!r}.")
    family_dir = _root(root) / name
    if not family_dir.is_dir():
        raise FileNotFoundError(f"no family {family!r}; available: {list_families(root=root)}.")
    return family_dir


def _relative(name: str, what: str) -> PurePosixPath:
    """Parse `name` as a relative path that cannot leave the tree it is joined to."""
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"{what} must be a relative path inside the tree, got {name!r}.")
    return path
