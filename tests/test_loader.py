"""The loader, against a throwaway data tree: nothing here depends on the shipped data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from isinglib import generators
from isinglib.io import npz
from isinglib.topology import cycle

import isinglib_benchmarks as bm


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A flat family and a nested one whose instance name contains a dot."""
    (tmp_path / "flat").mkdir()
    (tmp_path / "nested" / "sub").mkdir(parents=True)
    npz.write(generators.constant(cycle(5)), tmp_path / "flat" / "C5.npz")
    npz.write(generators.pm_one(cycle(6), rng=0), tmp_path / "nested" / "sub" / "pm1s_80.0.npz")
    return tmp_path


def test_listed_names_load(tree: Path) -> None:
    assert bm.list_families(root=tree) == ["flat", "nested"]
    assert bm.list_instances("nested", root=tree) == ["sub/pm1s_80.0"]
    assert bm.load("flat", "C5", root=tree) == generators.constant(cycle(5))


def test_a_dot_in_the_name_is_not_a_suffix(tree: Path) -> None:
    """`with_suffix(".npz")` would look for `pm1s_80.npz`."""
    assert bm.load("nested", "sub/pm1s_80.0", root=tree) == generators.pm_one(cycle(6), rng=0)


@pytest.mark.parametrize("instance", ["../flat/C5", "/etc/passwd", "sub\\x", ""])
def test_instance_cannot_leave_the_tree(tree: Path, instance: str) -> None:
    with pytest.raises(ValueError, match="instance"):
        bm.load("flat", instance, root=tree)


@pytest.mark.parametrize("family", ["..", "flat/sub", "/flat"])
def test_family_must_be_one_name_inside_the_tree(tree: Path, family: str) -> None:
    with pytest.raises(ValueError, match="family"):
        bm.load(family, "C5", root=tree)


def test_best_spins_unpack_to_the_stored_state(tree: Path) -> None:
    """Five spins pack into one byte with three bits of padding, which must not leak back."""
    spins = np.array([1.0, -1.0, -1.0, 1.0, 1.0])
    packed = np.packbits(spins > 0).tobytes().hex()
    index = {"flat": {"C5": {"best": {"energy": -1.0, "optimal": False, "reference": "test", "spins": packed}}}}
    (tree / "index.json").write_text(json.dumps(index))
    stored = bm.best_spins("flat", "C5", root=tree)
    assert stored is not None
    assert np.array_equal(stored, spins)
    assert bm.best_spins("nested", "sub/pm1s_80.0", root=tree) is None


def test_best_energy_reads_the_index(tree: Path) -> None:
    index = {"flat": {"C5": {"best": {"energy": -3.0, "optimal": True, "reference": "test"}}}}
    (tree / "index.json").write_text(json.dumps(index))
    assert bm.best_energy("flat", "C5", root=tree) == -3.0
    assert bm.best_energy("nested", "sub/pm1s_80.0", root=tree) is None
