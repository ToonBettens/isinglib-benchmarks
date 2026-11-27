# Translation

Everything the package ships is generated here. One script per family turns its
inputs into the npz tree and that family's section of `index.json`:

```
upstream/<family>/        raw files, exactly as downloaded   ─┐
translate/<family>.py     how to read them                    ├─►  src/isinglib_benchmarks/data/<family>/**.npz
claims/<family>.toml      best values beyond upstream        ─┘    src/isinglib_benchmarks/data/index.json
```

The output is a pure function of those inputs: rerunning a script on unchanged inputs
gives byte-identical files. Never edit the output by hand, change an input and rerun.

```bash
uv run python translate/biqmac.py           # --fetch downloads missing upstream files
uv run python translate/gset.py             # about a minute: the largest graphs have 10000 nodes
uv run python translate/k2000.py --fetch    # K2000; its 22 MB upstream file is not in git, --fetch downloads it
uv run python translate/spinglass.py        # generated families: spinglass, motifs
uv run python translate/solve.py spinglass  # reference energies for unclaimed instances, then rerun the above
uv run pytest                               # checks the output against itself
```

Rerun a family's script after changing its upstream files, its script or
`translate/_common.py`, its claims (see [`claims/README.md`](../claims/README.md)),
or anything in isinglib that changes how instances are encoded or written.

## Files

- `_common.py`: helpers every family uses, each doing one thing. `upstream` verifies
  (or with `--fetch` downloads) a raw file, `write_instance` writes one npz,
  `load_claims` reads a family's claims, `best` merges one instance's claims into its
  `best` block, and `write_family` replaces one family's section of `index.json`.
  Plus one `parse_*` per upstream file format, reading it into the `Problem` it
  describes: `parse_rudy` (weighted graphs as max-cut, used by BiqMac and Gset) and
  `parse_biq_sparse` (BiqMac's QUBO matrices). A new format gets its own `parse_*`.
- `<family>.py`: one per family, owning its whole run from top to bottom: where its
  upstream comes from, how to read it, its references and published values.
- `solve.py`: appends reference energies for a generated family's unclaimed instances to its
  claims, proven by `branch_and_bound` up to n = 32, else the best of SA and tabu runs.

## Generated families

`spinglass` and `motifs` have no upstream: their script calls isinglib with fixed seeds and
ships the result, so a later change to a generator or to numpy's random streams does not change
them. `origin.generator` records the call in place of `origin.url`. Their best values come from
claims only, added by `solve.py`.

## The index entry

Every family writes the same shape per instance:

```json
"rudy/pm1s_80.0": {
  "sha256": "…",
  "origin": { "reference": "who made the instance", "url": "where it was downloaded" },
  "best":   { "energy": -79.0, "optimal": true, "reference": "who first reached it", "spins": "…" }
}
```

- `sha256` is the checksum of the shipped npz.
- `best.energy` is the native isinglib energy, the target for comparisons. `optimal`
  says whether `reference` proved it optimal; `spins`, when present, reach it exactly.
- `best` is absent when no value is known.

## Adding a family

1. Put the raw files in `upstream/<family>/` and note each sha256 and URL.
2. Write `translate/<family>.py` on the helpers: verify each raw file with `upstream(...)`,
   read it into a `Problem` with the right isinglib mapping, write it with `write_instance`,
   and build its entry: `origin` cites the instance's creator and source, and `best`
   comes from `best(problem, [published value, *claims])`, the published value converted to an
   energy. Fail on claims for instances that do not exist, then `write_family`.
3. Run it, then `uv run pytest`, and commit upstream, script and generated data together.
4. Check the encoding once, outside the repo: exact solvers must reproduce the
   published optima where they can, and heuristic runs must never beat a proven one.
