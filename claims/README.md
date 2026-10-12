# Claims

Best values for instances, beyond what their upstream publishes.

- `<family>.toml`: the claims on one family's instances, e.g. `biqmac.toml`.
- `references.toml`: citation table pointed to by claims.

## Format

Each block is one claim on the instance it names, as `list_instances` spells it.
An instance may have several, anywhere in the file:

```toml
[["beasley/bqp500-2"]]
energy = -128339.0            # native isinglib energy, as in index.json
reference = "palubeckis2004"  # key in references.toml
spins = "7ef659a6..."         # optional: a state reaching `energy` exactly
optimal = true                # optional: only if the reference proves this value optimal
```

- `energy` is the isinglib energy, not the value a paper prints.
- `reference` is always a key in `references.toml`:

  ```toml
  palubeckis2004 = "G. Palubeckis, Multistart tabu search strategies for ..., 2004."
  ```

- `spins` packs a ±1 state, bit 1 for +1:

  ```python
  np.packbits(spins > 0).tobytes().hex()
  ```

## Merging

`translate/<family>.py` merges each instance's claims into the `best` block of
`index.json` with the best claim taking priority. The origin's solution holds as fallback.

- The lowest energy wins. An equal energy only adds a proof (`optimal = true`) or spins.
- Spins are kept only if they reach the final best energy exactly.
- A claim worse than the best is reported and ignored.

Translation stops on:

- spins that do not reproduce their claim's `energy`.
- a claim below a value proven optimal (a wrong encoding or a wrong claim).
- a claim on an instance that does not exist.
- a `reference` that is not a key in `references.toml`.
- a missing `energy` or `reference`, or any other field.

Nothing changes in `index.json` until you rerun the translation:

```bash
uv run python translate/biqmac.py
uv run pytest
```
