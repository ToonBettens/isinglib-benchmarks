r"""Translate the BiqMac library from `upstream/biqmac/` into the shipped data tree.

Run from the repo root: `uv run python translate/biqmac.py [--fetch]`.
It rewrites `data/biqmac/` and the "biqmac" family of `index.json`.

Upstream (https://biqmac.aau.at/biqmaclib.html) is kept unmodified: one tarball
per subfamily plus the library's report, `biqmaclib.tex`, whose tables give each
instance's value. A value is optimal unless the report marks it as a bound
(`$\le$`), in which case it is the best known.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
from pathlib import Path

from _common import (
    DATA,
    REPO,
    best,
    load_claims,
    parse_biq_sparse,
    parse_rudy,
    upstream,
    write_family,
    write_instance,
)

UPSTREAM = REPO / "upstream" / "biqmac"
FAMILY = "biqmac"

LIBRARY = "https://biqmac.aau.at/"
REFERENCE = (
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


def report_values(tex: str) -> dict[str, tuple[int, bool]]:
    """Map each instance in the report's tables to (value, proven optimal).

    A row is `name & ... & value \\\\`. The value is the cell marked as a bound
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


# Problem class -> (reader, published value -> Ising energy). The encodings make
# the energy the QUBO objective itself, and minus the cut.
CLASSES = {
    "maxcut": (parse_rudy, lambda value: -float(value)),
    "qubo": (parse_biq_sparse, lambda value: float(value)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate the BiqMac library into the data tree.")
    parser.add_argument("--fetch", action="store_true", help="download missing upstream files")
    args = parser.parse_args()

    report = upstream(UPSTREAM / REPORT[0], REPORT[1], LIBRARY + REPORT[0], fetch=args.fetch)
    values = report_values(report.read_text(encoding="utf-8"))
    claims = load_claims(FAMILY)

    shutil.rmtree(DATA / FAMILY, ignore_errors=True)
    family_entries = {}
    for subfamily, (tarball, sha256, directory, problem_class, origin) in SUBFAMILIES.items():
        url = LIBRARY + "library/tar_files/" + tarball
        archive = upstream(UPSTREAM / tarball, sha256, url, fetch=args.fetch)
        read, to_energy = CLASSES[problem_class]
        with tarfile.open(archive) as tar:
            members = {Path(m.name).name.removesuffix(".sparse"): m for m in tar.getmembers() if m.isfile()}
            for name in sorted(set(members) - set(values)):
                print(f"skipped {subfamily}/{name}: no value in the report")
            for name in sorted(set(members) & set(values)):
                extracted = tar.extractfile(members[name])
                assert extracted is not None
                problem = read(extracted.read().decode())
                instance = f"{subfamily}/{name}"
                value, optimal = values[name]
                report = {"energy": to_energy(value), "optimal": optimal, "reference": REFERENCE}
                family_entries[instance] = {
                    "sha256": write_instance(problem, FAMILY, instance),
                    "origin": {
                        "reference": f"{origin} Taken from: {REFERENCE}",
                        "url": LIBRARY + directory + Path(members[name].name).name,
                    },
                    "best": best(problem, [report, *claims.get(instance, [])]),
                }

    if unknown := sorted(set(claims) - set(family_entries)):
        raise ValueError(f"claims/{FAMILY}.toml has claims on instances that do not exist: {unknown}.")
    write_family(FAMILY, family_entries)
    certified = sum("spins" in (entry["best"] or {}) for entry in family_entries.values())
    print(f"{FAMILY}: wrote {len(family_entries)} instances, {certified} with spins")


if __name__ == "__main__":
    main()
