r"""Translate the BiqMac library from `upstream/biqmac/` into the shipped data tree.

Run from the repo root: `uv run python scripts/biqmac.py [--fetch]`.
It rewrites `data/biqmac/` and the "biqmac" family of `index.json`.

Upstream (https://biqmac.aau.at/biqmaclib.html) is kept unmodified: one tarball
per subfamily plus the library's report, `biqmaclib.tex`, whose tables give each
instance's value. A value is optimal unless the report marks it as a bound
(`$\le$`), in which case it is the best known.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from isinglib import Problem
from isinglib.io import npz
from isinglib.mappings import maxcut, qubo

REPO = Path(__file__).resolve().parent.parent
UPSTREAM = REPO / "upstream" / "biqmac"
DATA = REPO / "src" / "isinglib_benchmarks" / "data"
FAMILY = "biqmac"

LIBRARY = "https://biqmac.aau.at/"
CITATION = (
    "A. Wiegele, Biq Mac Library - A collection of Max-Cut and quadratic 0-1 programming instances "
    "of medium size, Alpen-Adria-Universität Klagenfurt, 2007."
)
REPORT = ("biqmaclib.tex", "71c82e7c7b7a8467d9ad71e3417acb502b7d3f0b6fe3520afb2d305d11b5e175")

# Subfamily -> (tarball, sha256, upstream directory, problem class, origin to cite next to the library).
SUBFAMILIES: dict[str, tuple[str, str, str, str, str]] = {
    "rudy": (
        "rudy_all.tar.gz",
        "fc201c1f05eed6854f53d3612b3723bab70224f3dae941e044197082605a774f",
        "library/mac/rudy/",
        "maxcut",
        "Generated with rudy (G. Rinaldi, rudy, a graph generator, 1998).",
    ),
    "ising": (
        "ising_all.tar.gz",
        "bc2ac4ac62fc8d516fb05aabd80546a7dfc627df3a60e135115085175457fe0c",
        "library/mac/ising/",
        "maxcut",
        "F. Liers, M. Jünger, G. Reinelt, G. Rinaldi, Computing exact ground states of hard Ising spin "
        "glass problems by branch-and-cut, in New Optimization Algorithms in Physics, Wiley, 2004.",
    ),
    "beasley": (
        "beasley_all.tar.gz",
        "4fa28b3308444b4414b127d76082f69a004d785ac827ce00cf46e111fb1a9553",
        "library/biq/beasley/",
        "qubo",
        "J. E. Beasley, Heuristic algorithms for the unconstrained binary quadratic programming problem, "
        "Imperial College London, 1998; OR-Library, where they are stated as maximization problems.",
    ),
    "gka": (
        "gka_sparse_all.tar.gz",
        "3bc8b786d3c9031e15a0695021d9a8a96873177bc3203103007efead7b0dce70",
        "library/biq/gka/",
        "qubo",
        "F. Glover, G. Kochenberger, B. Alidaee, Adaptive memory tabu search for binary quadratic "
        "programs, Management Science 44(3):336-345, 1998.",
    ),
    "be": (
        "be_sparse_all.tar.gz",
        "efdad9cf89aa7a8dd8d5567fa4322f84008cdd86017535e5fe368ec5ee3d1de2",
        "library/biq/be/",
        "qubo",
        "A. Billionnet, S. Elloumi, Using a mixed integer quadratic programming solver for the "
        "unconstrained quadratic 0-1 problem, Mathematical Programming 109(1):55-68, 2007.",
    ),
}

# A value cell of the report's tables, optionally marked as a bound.
VALUE = re.compile(r"(\$\\[lg]e\$)?\s*(-?\d+)")


def upstream(name: str, sha256: str, url: str, *, fetch: bool) -> Path:
    """Return the verified upstream file, downloading it first if allowed and missing."""
    path = UPSTREAM / name
    if not path.is_file():
        if not fetch:
            raise FileNotFoundError(f"{path} is missing; rerun with --fetch to download it from {url}.")
        UPSTREAM.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: sha256 {digest} does not match the recorded {sha256}.")
    return path


def report_values(tex: str) -> dict[str, tuple[int, bool]]:
    """Map each instance in the report's tables to (value, proven optimal).

    A row is `name & ... & value \\`. The value is the cell marked as a bound
    if there is one (a lower bound may follow it), else the last cell.
    """
    values = {}
    for line in tex.splitlines():
        row = line.strip()
        if "&" not in row or not row.endswith("\\\\"):
            continue
        name, *cells = (cell.strip() for cell in row.removesuffix("\\\\").split("&"))
        marked = [cell for cell in cells if cell.startswith("$")]
        match = VALUE.fullmatch(marked[0] if marked else cells[-1])
        if match is not None:
            values[name.replace("\\_", "_")] = (int(match[2]), match[1] is None)
    return values


def read_rudy(text: str) -> Problem:
    """Parse a rudy-format weighted graph as the max-cut `Problem` with `E(s) = -cut(s)`."""
    n, edges = _entries(text)
    src, dst, weight = edges[:, 0].astype(int) - 1, edges[:, 1].astype(int) - 1, edges[:, 2]
    keep = src != dst
    w = np.zeros((n, n))
    np.add.at(w, (src[keep], dst[keep]), weight[keep])
    np.add.at(w, (dst[keep], src[keep]), weight[keep])
    return maxcut.encode(w)


def read_sparse_qubo(text: str) -> Problem:
    """Parse a BiqMac `.sparse` QUBO as the `Problem` with `E(s) = yᵀQy` at `y = (s + 1) / 2`."""
    n, entries = _entries(text)
    i, k, v = entries[:, 0].astype(int) - 1, entries[:, 1].astype(int) - 1, entries[:, 2]
    q = np.zeros((n, n))
    np.add.at(q, (i, k), v)
    off = i != k
    np.add.at(q, (k[off], i[off]), v[off])
    return qubo.encode(q)


def _entries(text: str) -> tuple[int, np.ndarray]:
    """Split a BiqMac file into `n` and its `(m, 3)` entry list, checking `m` against the header."""
    header, *rows = (line for line in text.splitlines() if line.strip() and not line.startswith("#"))
    n, m = (int(token) for token in header.split())
    entries = np.loadtxt(rows, ndmin=2)
    if entries.shape != (m, 3):
        raise ValueError(f"header promises {m} entries, found {entries.shape[0]}.")
    return n, entries


# Problem class -> (reader, published value -> Ising energy). The encodings make
# the energy the QUBO objective itself, and minus the cut.
CLASSES = {
    "maxcut": (read_rudy, lambda value: -float(value)),
    "qubo": (read_sparse_qubo, lambda value: float(value)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate the BiqMac library into the data tree.")
    parser.add_argument("--fetch", action="store_true", help="download missing upstream files")
    args = parser.parse_args()

    report = upstream(*REPORT, LIBRARY + REPORT[0], fetch=args.fetch)
    values = report_values(report.read_text(encoding="utf-8"))

    shutil.rmtree(DATA / FAMILY, ignore_errors=True)
    entries = {}
    for subfamily, (tarball, sha256, directory, problem_class, origin) in SUBFAMILIES.items():
        archive = upstream(tarball, sha256, LIBRARY + "library/tar_files/" + tarball, fetch=args.fetch)
        with tarfile.open(archive) as tar:
            members = {Path(m.name).name.removesuffix(".sparse"): m for m in tar.getmembers() if m.isfile()}
            read, energy = CLASSES[problem_class]
            for name in sorted(set(members) - set(values)):
                print(f"skipped {subfamily}/{name}: no value in the report")
            for name in sorted(set(members) & set(values)):
                extracted = tar.extractfile(members[name])
                assert extracted is not None
                problem = read(extracted.read().decode())
                instance = f"{subfamily}/{name}"
                target = DATA / FAMILY / f"{instance}.npz"
                target.parent.mkdir(parents=True, exist_ok=True)
                npz.write(problem, target, overwrite=True)
                value, optimal = values[name]
                entries[instance] = {
                    "problem": problem_class,
                    "published_value": value,
                    "best_known_energy": energy(value),
                    "optimal": optimal,
                    "citation": f"{CITATION} {origin}",
                    "source_url": LIBRARY + directory + Path(members[name].name).name,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }

    index_path = DATA / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index[FAMILY] = entries
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{FAMILY}: wrote {len(entries)} instances")


if __name__ == "__main__":
    main()
