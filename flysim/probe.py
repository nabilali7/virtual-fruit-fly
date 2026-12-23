"""Named groups of neurons: what we stimulate and what we listen to.

Sides are the ones in the FlyWire annotations. The reference notebook calls the same
neurons by the opposite side: its "right" lists are "left" here (see README).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

# Output neurons: label -> cell type in the annotations
OUTPUTS = {
    "DNa02": "DNa02", "DNa01": "DNa01", "DNp09": "DNp09", "DNg100": "DNg100", "MDN": "MDN",
    "DNp01": "DNp01", "MN9": "CB0701", "aDN1": "DNg62", "aDN2": "DNge078",
}
SMELL = ("ORN_DM1", "ORN_VA2", "ORN_DM4", "ORN_DM2")
SUGAR, WATER = ("LB3b", "LB3c"), ("LB3a",)


def group(brain, name: str, side: str | None = None) -> np.ndarray:
    """Input neurons by plain name, or a notebook list such as `neu_water`."""
    if name in brain.notebook:
        return brain.from_ids(brain.notebook[name])
    types = {"looming": ("LC4", "LPLC2"), "smell": SMELL, "sugar": SUGAR,
             "water": WATER}.get(name, (name,))
    return np.concatenate([brain.find(t, side) for t in types])


_brain = None


def _trial(job):
    global _brain
    if _brain is None:
        from .brain import Brain
        _brain = Brain()
    b = _brain
    stimuli, corrected, ms, seed = job
    if b.corrected != corrected:
        b.use(corrected)
    b.reset(seed)
    driven = np.zeros(b.n, bool)
    inputs = []
    for name, side, hz in stimuli:
        i = group(b, name, side)
        assert len(i), (name, side)
        inputs.append((i, hz))
        driven[i] = True
    b.set_inputs(inputs)
    counts = b.run(ms)
    out = {}
    for label, cell_type in OUTPUTS.items():
        for s in ("left", "right"):
            i = b.find(cell_type, s)
            out[label, s] = counts[i].mean() / ms * 1000 if len(i) else np.nan
    b.set_inputs([])  # does activity die out once the input stops?
    b.run(1500)
    out["after"] = int((b.run(200) > 0).sum())
    out["active"] = int(((counts > 0) & ~driven).sum())
    return out


def experiment(jobs, seeds=4, ms=1000, workers=4, corrected=True):
    """jobs: {name: [(group, side, Hz), ...]}. Returns {name: [one dict per seed]}."""
    names = list(jobs)
    flat = [(jobs[n], corrected, ms, s) for n in names for s in range(1, seeds + 1)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_trial, flat))
    return {n: results[i * seeds:(i + 1) * seeds] for i, n in enumerate(names)}


def show(results):
    print(f"{'input':32}" + "".join(f"{o:>13}" for o in OUTPUTS) + f"{'active':>8}{'after':>7}")
    for name, runs in results.items():
        cells = []
        for o in OUTPUTS:
            l, r = (np.mean([x[o, s] for x in runs]) for s in ("left", "right"))
            cells.append(f"{l:5.0f} |{r:4.0f}" if l > .4 or r > .4 else ".")
        active = [x["active"] for x in runs]
        print(f"{name:32}" + "".join(f"{c:>13}" for c in cells)
              + f"{np.mean(active):8.0f}{np.mean([x['after'] for x in runs]):7.0f}  ({min(active)}-{max(active)})")
