"""The shipped data tree: every file loads, and its metadata is consistent with it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import isinglib
import isinglib.generators
import pytest

import isinglib_benchmarks as bm

DATA = Path(bm.__file__).parent / "data"
INSTANCES = [(family, instance) for family in bm.list_families() for instance in bm.list_instances(family)]


@pytest.mark.parametrize(("family", "instance"), INSTANCES)
def test_instance_matches_its_metadata(family: str, instance: str) -> None:
    problem = bm.load(family, instance)
    meta = bm.info(family, instance)
    assert meta is not None
    digest = hashlib.sha256((DATA / family / f"{instance}.npz").read_bytes()).hexdigest()
    assert digest == meta["sha256"]
    assert set(meta["origin"]) in ({"reference", "url"}, {"reference", "generator"})
    if "best" in meta:
        assert {"energy", "optimal", "reference"} <= set(meta["best"]) <= {"energy", "optimal", "reference", "spins"}
        spins = bm.best_spins(family, instance)
        if spins is not None:
            assert problem.energy(spins) == meta["best"]["energy"]


def test_index_and_data_tree_list_the_same_instances() -> None:
    """Every index entry has its file, and every shipped file has an entry."""
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    indexed = {(family, name) for family, entries in index.items() for name in entries}
    assert set(INSTANCES) - indexed == set(), "shipped files without an index entry"
    assert indexed - set(INSTANCES) == set(), "index entries without a file"


GENERATED = [
    (family, instance, meta["origin"]["generator"])
    for family, instance in INSTANCES
    if (meta := bm.info(family, instance)) and meta["origin"].get("generator", "").startswith("isinglib.generators.")
]


@pytest.mark.parametrize(("family", "instance", "call"), GENERATED)
def test_generated_instance_still_regenerates(family: str, instance: str, call: str) -> None:
    """A failure means isinglib or numpy now generates a different instance; the shipped one stays valid."""
    assert eval(call, {"isinglib": isinglib}) == bm.load(family, instance)
