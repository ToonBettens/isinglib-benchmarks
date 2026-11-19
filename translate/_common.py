"""Shared pieces of the translation: upstream files, claims and the index.

The index entry every family writes, and the rules a translation script follows,
are described in `translate/README.md`; the claim format and how claims are merged
into `best`, in `claims/README.md`.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from isinglib import Problem
from isinglib.dtypes import FloatArray
from isinglib.io import npz
from isinglib.mappings import maxcut, qubo

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "src" / "isinglib_benchmarks" / "data"
CLAIMS = REPO / "claims"
FIELDS = {"energy", "reference", "optimal", "spins"}


def upstream(path: Path, sha256: str, url: str, *, fetch: bool) -> Path:
    """Return the verified upstream file, downloading it first if allowed and missing."""
    if not path.is_file():
        if not fetch:
            raise FileNotFoundError(f"{path} is missing; rerun with --fetch to download it from {url}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: sha256 {digest} does not match the recorded {sha256}.")
    return path


# Upstream formats: each `parse_*` reads one file format into the `Problem` it describes.


def parse_rudy(text: str) -> Problem:
    """A weighted graph in rudy's format, as the max-cut `Problem` with `E(s) = -cut(s)`.

    A line `n m`, then `m` lines `i j w`: an edge between nodes `i` and `j`
    (numbered from 1) of weight `w`. As on the BiqMac solver's page, self-loops
    are ignored and repeated edges summed. Used by BiqMac's max-cut instances and Gset.
    """
    n, i, j, w = _triples(text)
    keep = i != j
    weights = np.zeros((n, n))
    np.add.at(weights, (i[keep], j[keep]), w[keep])
    np.add.at(weights, (j[keep], i[keep]), w[keep])
    return maxcut.encode(weights)


def parse_biq_sparse(text: str) -> Problem:
    """A QUBO in BiqMac's `.sparse` format, as the `Problem` with `E(s) = yᵀQy` at `y = (s + 1) / 2`.

    A line `n m`, then `m` lines `i j q`: the entry `Q_ij = q` of a symmetric `Q`
    (indices from 1), standing for `Q_ji` too, so an off-diagonal entry adds
    `2 q y_i y_j` to the objective.
    """
    n, i, j, q = _triples(text)
    matrix = np.zeros((n, n))
    np.add.at(matrix, (i, j), q)
    off = i != j
    np.add.at(matrix, (j[off], i[off]), q[off])
    return qubo.encode(matrix)


def _triples(text: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Split a `n m` + `m` lines `i j v` file into `n` and 0-based `i`, `j` and `v`, checking `m`.

    Blank lines and comment lines starting with `#` are skipped.
    """
    header, *rows = (line for line in text.splitlines() if line.strip() and not line.startswith("#"))
    n, m = (int(token) for token in header.split())
    table = np.loadtxt(rows, ndmin=2)
    if table.shape != (m, 3):
        raise ValueError(f"header promises {m} entries, found {table.shape[0]}.")
    return n, table[:, 0].astype(int) - 1, table[:, 1].astype(int) - 1, table[:, 2]


def pack_spins(spins: FloatArray) -> str:
    """Pack ±1 spins as hex, bit 1 for +1: the format of `best.spins`."""
    return np.packbits(np.asarray(spins) > 0).tobytes().hex()


def unpack_spins(packed: str, n: int) -> FloatArray:
    """Inverse of `pack_spins` for `n` spins."""
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype=np.uint8), count=n)
    return np.where(bits == 1, 1.0, -1.0)


def write_instance(problem: Problem, family: str, instance: str) -> str:
    """Write `problem` to the data tree and return the file's sha256."""
    target = DATA / family / f"{instance}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    npz.write(problem, target, overwrite=True)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def load_claims(family: str) -> dict[str, list[dict[str, Any]]]:
    """Read `claims/<family>.toml` into instance -> its claims, in file order, references resolved."""
    path = CLAIMS / "references.toml"
    references = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    path = CLAIMS / f"{family}.toml"
    claims = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for instance, blocks in claims.items():
        if not isinstance(blocks, list):
            raise ValueError(f"{path}: write claims on {instance!r} as [[{instance!r}]] blocks, not [{instance!r}].")
        for block in blocks:
            if not {"energy", "reference"} <= set(block) <= FIELDS:
                raise ValueError(
                    f"{path}: a claim on {instance!r} needs `energy` and `reference`, may add `optimal`, `spins`; "
                    f"got {sorted(block)}."
                )
            if block["reference"] not in references:
                raise ValueError(
                    f"{path}: reference {block['reference']!r} is not a key in {CLAIMS / 'references.toml'}."
                )
            block["reference"] = references[block["reference"]]
    return claims


def best(problem: Problem, claims: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Merge `claims` in order into the `best` block, or None if there are none."""
    block: dict[str, Any] | None = None
    for claim in claims:
        energy, optimal, reference = float(claim["energy"]), claim.get("optimal", False), claim["reference"]
        if "spins" in claim and (reached := problem.energy(unpack_spins(claim["spins"], problem.n))) != energy:
            raise ValueError(f"{reference!r} claims energy {energy}, its spins give {reached}.")
        if block is None or energy < block["energy"]:
            if block is not None and block["optimal"]:
                raise ValueError(f"{reference!r} claims {energy}, below the proven optimum {block['energy']}.")
            block = {"energy": energy, "optimal": optimal, "reference": reference}
        elif energy > block["energy"]:
            if optimal:
                raise ValueError(f"{reference!r} claims {energy} is optimal, but {block['energy']} is known.")
            print(f"ignored {reference!r}: its {energy} does not improve on {block['energy']}")
            continue
        elif optimal and not block["optimal"]:
            block.update(optimal=True, reference=reference)
        if "spins" in claim:
            block.setdefault("spins", claim["spins"])
    return block


def generated_origin(reference: str, call: str) -> dict[str, str]:
    """The `origin` of a generated instance: who defined the model, and the call that made it."""
    return {"reference": reference, "generator": call}


def write_family(family: str, family_entries: dict[str, Any]) -> None:
    """Replace `family`'s entries in `index.json`, leaving the other families untouched."""
    path = DATA / "index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    index[family] = family_entries
    path.write_text(json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
