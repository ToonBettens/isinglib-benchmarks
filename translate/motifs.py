"""Build the motifs, tiny hand-made instances that each isolate one mechanism, into the shipped data tree.

Run from the repo root: `uv run python translate/motifs.py`.
It rewrites `data/motifs/` and the "motifs" family of `index.json`.

Each motif is one call, recorded verbatim as `origin.generator`. Reference energies come from
claims only: `translate/solve.py motifs` adds them.
"""

from __future__ import annotations

import shutil

import numpy as np
from _common import DATA, best, generated_origin, load_claims, write_family, write_instance
from isinglib import Problem
from isinglib.generators import constant, mattis
from isinglib.topology.regular import complete, cycle

FAMILY = "motifs"
REFERENCE = "Hand-made motif, isinglib-benchmarks."


def clusters(k: int, size: int, inside: float, between: float) -> Problem:
    """`k` ferromagnetic cliques of `size` spins (coupling `inside`), every pair across cliques coupled by `between`."""
    block = np.kron(np.eye(k), np.ones((size, size)))
    j = np.where(block > 0, inside, between)
    np.fill_diagonal(j, 0.0)
    return Problem(j)


# Instance -> the call that builds it.
MOTIFS = {
    "triangle": "constant(complete(3), -1.0)",  # frustrated: ties, a spin that can never be happy
    "ring_8": "constant(cycle(8), 1.0)",  # ferromagnetic ring: a domain wall moves on zero fields
    "clusters_8": "clusters(2, 4, 1.0, -0.1)",  # weakly coupled clusters
    "mattis_8": "mattis(complete(8), [1, -1, 1, 1, -1, -1, 1, -1])",  # planted: known ground state, no frustration
}
NAMESPACE = {"clusters": clusters, "complete": complete, "constant": constant, "cycle": cycle, "mattis": mattis}


def main() -> None:
    claims = load_claims(FAMILY)

    shutil.rmtree(DATA / FAMILY, ignore_errors=True)
    family_entries = {}
    for name, call in MOTIFS.items():
        problem = eval(call, dict(NAMESPACE))
        entry = {"sha256": write_instance(problem, FAMILY, name), "origin": generated_origin(REFERENCE, call)}
        if (block := best(problem, claims.get(name, []))) is not None:
            entry["best"] = block
        family_entries[name] = entry

    if unknown := sorted(set(claims) - set(family_entries)):
        raise ValueError(f"claims/{FAMILY}.toml has claims on instances that do not exist: {unknown}.")
    write_family(FAMILY, family_entries)
    print(f"{FAMILY}: wrote {len(family_entries)} instances")


if __name__ == "__main__":
    main()
