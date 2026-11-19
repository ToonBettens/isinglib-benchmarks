"""Find reference energies for a generated family and append them to its claims.

Run from the repo root after the family's own script: `uv run python translate/solve.py <family>`,
then rerun `translate/<family>.py` to merge the new claims into `index.json`.

Only instances without a claim are solved. Up to `EXACT_N` spins `branch_and_bound` proves the
optimum; above, the value is the best of `RUNS` simulated-annealing and `RUNS` tabu runs, not proven.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

from _common import CLAIMS, load_claims, pack_spins
from isinglib.solvers import branch_and_bound, simulated_annealing, tabu_search

import isinglib_benchmarks as bm

EXACT_N = 32  # branch_and_bound takes seconds at n = 32 on SK, minutes at 40
RUNS = 16
SWEEPS = 10_000  # per annealing run
TABU_STEPS = 100  # per spin, per tabu run

EXACT = "isinglib-bnb-2026-11-19"
HEURISTIC = "isinglib-sa-tabu-2026-11-19"


def solve(problem):
    """Return (energy, spins, optimal) for the problem."""
    if problem.n <= EXACT_N:
        spins = branch_and_bound(problem).spins
        return problem.energy(spins), spins, True
    found = [simulated_annealing(problem, n_sweeps=SWEEPS, rng=seed).spins for seed in range(RUNS)]
    found += [tabu_search(problem, n_steps=TABU_STEPS * problem.n, rng=seed).spins for seed in range(RUNS)]
    energies = [problem.energy(spins) for spins in found]
    best = min(range(len(found)), key=energies.__getitem__)
    hits = sum(energy == energies[best] for energy in energies)
    print(f"  best reached by {hits} of {len(found)} runs", flush=True)
    return energies[best], found[best], False


def claim(family: str, name: str) -> str:
    """Solve one instance and return its claim block."""
    problem = bm.load(family, name)
    energy, spins, optimal = solve(problem)
    print(f"{name}: n = {problem.n}, energy {energy!r}", flush=True)
    block = f'[["{name}"]]\nenergy = {energy!r}\nreference = "{EXACT if optimal else HEURISTIC}"\n'
    return block + f'spins = "{pack_spins(spins)}"\n' + ("optimal = true\n" if optimal else "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Append reference energies for a generated family to its claims.")
    parser.add_argument("family")
    family = parser.parse_args().family

    claimed = set(load_claims(family))
    todo = [name for name in bm.list_instances(family) if name not in claimed]
    path = CLAIMS / f"{family}.toml"
    with ProcessPoolExecutor() as pool:  # each claim is appended as soon as it is found
        for block in pool.map(claim, [family] * len(todo), todo):
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            path.write_text(text + ("\n" if text else "") + block, encoding="utf-8")
    print(f"{family}: {len(todo)} new claims")


if __name__ == "__main__":
    main()
