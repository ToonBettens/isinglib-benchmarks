"""Translate K2000 from `upstream/K2000/` into the shipped data tree.

Run from the repo root: `uv run python translate/k2000.py [--fetch]`.
It rewrites `data/K2000/` and the "K2000" family of `index.json`.

K2000 is the complete graph on 2000 nodes with random ±1 weights that Inagaki et al. solved on their
coherent Ising machine; it has since become the standard dense max-cut test of Ising machines.
The upstream file is the copy in OpenIsing (MIT), in rudy's format except for a third token `x`
on its header line, which is dropped before parsing. At 22 MB the upstream file is not kept in git
(`.gitignore`): `--fetch` downloads it from the pinned commit and checks its sha256; the shipped npz is 1 MB.
"""

from __future__ import annotations

import argparse
import shutil

from _common import (
    DATA,
    REPO,
    best,
    load_claims,
    parse_rudy,
    upstream,
    write_family,
    write_instance,
)

UPSTREAM = REPO / "upstream" / "K2000"
FAMILY = "K2000"

COMMIT = "8be362e01208ad8d484dd009e80c07550385e664"
URL = f"https://raw.githubusercontent.com/KULeuven-MICAS/openising/{COMMIT}/ising/benchmarks/G/"
REFERENCE = (
    "T. Inagaki et al., A coherent Ising machine for 2000-node optimization problems, Science 354(6312):603-606, "
    "2016. Taken from: OpenIsing (KU Leuven MICAS), https://github.com/KULeuven-MICAS/openising"
)

# Instance -> sha256 of its upstream file.
SOURCES = {
    "K2000": "869b371dce792d04327f25787976c1220c1808870bd77bd0f0f0f98cf1c3995d",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate K2000 into the data tree.")
    parser.add_argument("--fetch", action="store_true", help="download missing upstream files")
    args = parser.parse_args()

    claims = load_claims(FAMILY)

    shutil.rmtree(DATA / FAMILY, ignore_errors=True)
    family_entries = {}
    for name, sha256 in SOURCES.items():
        path = upstream(UPSTREAM / f"{name}.txt", sha256, URL + f"{name}.txt", fetch=args.fetch)
        header, rest = path.read_text(encoding="utf-8").split("\n", 1)
        problem = parse_rudy(" ".join(header.split()[:2]) + "\n" + rest)  # `2000 1999000 x` -> `2000 1999000`
        entry = {
            "sha256": write_instance(problem, FAMILY, name),
            "origin": {"reference": REFERENCE, "url": URL + f"{name}.txt"},
        }
        if (block := best(problem, claims.get(name, []))) is not None:
            entry["best"] = block
        family_entries[name] = entry
        print(f"{name}: n = {problem.n}", flush=True)

    if unknown := sorted(set(claims) - set(family_entries)):
        raise ValueError(f"claims/{FAMILY}.toml has claims on instances that do not exist: {unknown}.")
    write_family(FAMILY, family_entries)
    print(f"{FAMILY}: wrote {len(family_entries)} instances")


if __name__ == "__main__":
    main()
