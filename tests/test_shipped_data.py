"""The shipped data tree: every file loads, and the index describes only files that exist."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import isinglib_benchmarks as bm

DATA = Path(bm.__file__).parent / "data"
INSTANCES = [(family, instance) for family in bm.list_families() for instance in bm.list_instances(family)]


@pytest.mark.parametrize(("family", "instance"), INSTANCES)
def test_instance_loads_and_matches_its_checksum(family: str, instance: str) -> None:
    problem = bm.load(family, instance)
    assert problem.n > 0
    meta = bm.info(family, instance)
    if meta is not None and "sha256" in meta:
        digest = hashlib.sha256((DATA / family / f"{instance}.npz").read_bytes()).hexdigest()
        assert digest == meta["sha256"]


def test_index_entries_point_at_files() -> None:
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    missing = [
        f"{family}/{name}"
        for family, entries in index.items()
        for name in entries
        if not (DATA / family / f"{name}.npz").is_file()
    ]
    assert missing == []
