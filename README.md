# isinglib-benchmarks

Benchmark instances for [isinglib](https://github.com/ToonBettens/isinglib): literature libraries (BiqMac, Gset, K2000) and
generated families (spinglass, motifs), shipped with the package as isinglib-native npz files. Nothing is downloaded at runtime.

```python
import isinglib_benchmarks as bm

bm.list_families()  # ["biqmac", ...]
bm.list_instances("biqmac")  # ["rudy/pm1s_80.0", ...]
problem = bm.load("biqmac", "rudy/pm1s_80.0")  # an isinglib Problem
bm.info("biqmac", "rudy/pm1s_80.0")  # citation, source, best-known value, checksum
bm.best_energy("biqmac", "rudy/pm1s_80.0")  # -79.0, or None if no value is known
bm.best_spins("biqmac", "rudy/pm1s_80.0")  # a state reaching it, or None
```

## Installing

isinglib-benchmarks is not on PyPI. With uv, one line installs it together with
[isinglib](https://github.com/ToonBettens/isinglib), which it needs:

```bash
uv add "git+https://github.com/ToonBettens/isinglib-benchmarks"   # in a uv project
uv pip install "git+https://github.com/ToonBettens/isinglib-benchmarks"   # in any environment
```

pip does not know where isinglib lives, so name both:

```bash
pip install "git+https://github.com/ToonBettens/isinglib@v0.2.0" \
            "git+https://github.com/ToonBettens/isinglib-benchmarks"
```

The data ships inside the package (about 18 MB): nothing is downloaded when you use it.

## Using it

Instances are addressed by family and a path within it, mirroring the data tree
`src/isinglib_benchmarks/data/<family>/<instance>.npz`. The files decide what exists:
drop your own npz into the tree and `load` and `list_instances` see it. `index.json`
only adds metadata, which `info` reads. Pass `root=` to any function to read a detached
tree instead of the shipped one.

## Licence

The code is MIT licensed, see [LICENSE](LICENSE). The instances are not: each belongs to
the authors of its source, which `info` names together with where it was taken from. Cite
that source when you use an instance. The generated families (spinglass, motifs) fall under
the MIT licence of this package.

## Development

```bash
uv sync
uv run ruff format
uv run ruff check
uv run ty check
uv run pytest
```

The data is generated: the scripts in `translate/` turn the raw files in `upstream/` and the
best values in `claims/` into the npz tree and `index.json`, see [`translate/README.md`](translate/README.md).
To add or improve a best value, see [`claims/README.md`](claims/README.md).
