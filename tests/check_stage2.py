"""Stage 2 checks. Run from the project folder with the launcher's Python:
  %USERPROFILE%\\.flysim\\env\\Scripts\\python.exe tests\\check_stage2.py   (about a minute)"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from flysim.brain import RING, Brain  # noqa: E402
from flysim.probe import experiment, show  # noqa: E402

L, R = "left", "right"


def same_as_reference(brain, name):
    """Replay scripted pulses and compare every spike with the original Brian2 model."""
    pulses = np.load(HERE / "data" / f"pulses_{name}.npz")
    ref = np.load(HERE / "data" / f"ref_{name}.npz")
    brain.use(False)
    brain.reset()
    brain.set_inputs([(pulses["exc"], 0)])
    mine = set()
    for step in range(int(pulses["steps"])):
        now = pulses["step"] == step
        kicks = pulses["step"][now] + RING, pulses["exc"][pulses["src"][now]]
        mine |= {(step, int(i)) for i in np.flatnonzero(brain.run(0.1, kicks))}
    return mine == set(zip(ref["t"].tolist(), ref["i"].tolist())), len(mine)


def main():
    brain, checks = Brain(), {}
    for name in ("sugar", "lc9"):
        same, n = same_as_reference(brain, name)
        checks[f"every spike equals the original model ({name}, {n} spikes)"] = same
    brain.use(True)
    brain.reset()
    brain.set_inputs([(brain.find("LC9"), 100)])
    t = time.perf_counter()
    brain.run(1000)
    speed = 1 / (time.perf_counter() - t)
    checks[f"whole brain at least at real time ({speed:.1f}x)"] = speed >= 1
    del brain

    jobs = {f"{t} {s}": [(t, s, 100)] for t in ("LC10a", "LC9", "LC16", "looming") for s in (L, R)}
    jobs |= {"sugar notebook R": [("neu_sugar", None, 150)],
             "sugar notebook L": [("neu_sugar_left", None, 150)],
             "sugar right": [("sugar", R, 150)], "water": [("neu_water", None, 200)],
             "antenna JO-C/E": [("neu_JON_CE", None, 150)],
             "antenna JO-F": [("neu_JON_F", None, 150)],
             "smell 30": [("smell", None, 30)], "smell 100": [("smell", None, 100)]}
    r = experiment(jobs, seeds=3)
    print("Corrected wiring. Hz, left | right, mean of 3 runs. 'after' = still firing 1.5 s "
          "after the input stops")
    show(r)
    raw = experiment({k: jobs[k] for k in ("LC10a left", "sugar right", "smell 30")},
                     seeds=2, corrected=False)
    print("Wiring as published")
    show(raw)

    def hz(name, cell, side):
        return np.mean([x[cell, side] for x in r[name]])

    def every(name, test):
        return all(test(x) for x in r[name])

    checks |= {
        "LC10a: turns toward (same-side DNa02), both sides, every run":
            every("LC10a left", lambda x: x["DNa02", L] > 5 * x["DNa02", R] + 10)
            and every("LC10a right", lambda x: x["DNa02", R] > 5 * x["DNa02", L] + 10),
        "LC9: DNp09 (same side) and DNg100 fire, both sides":
            hz("LC9 left", "DNp09", L) > 20 and hz("LC9 right", "DNp09", R) > 20
            and min(hz(f"LC9 {s}", "DNg100", t) for s in (L, R) for t in (L, R)) > 20,
        "LC16: opposite-side DNa02, both sides":
            hz("LC16 left", "DNa02", R) > 5 * hz("LC16 left", "DNa02", L)
            and hz("LC16 right", "DNa02", L) > 5 * hz("LC16 right", "DNa02", R),
        "looming: giant fibre fires hard on both sides":
            min(hz(f"looming {s}", "DNp01", t) for s in (L, R) for t in (L, R)) > 50,
        "sugar: MN9 fires (both notebook lists, and right-labelled cells)":
            min(hz(f"sugar {n}", "MN9", s) for n in ("notebook R", "notebook L", "right")
                for s in (L, R)) > 5,
        "water: MN9 fires": hz("water", "MN9", R) > 5,
        "antenna JO-C/E: a grooming neuron fires":
            max(hz("antenna JO-C/E", c, s) for c in ("aDN1", "aDN2") for s in (L, R)) > 5,
        "smell stays under 2,000 neurons and is silent 1.5 s after it stops":
            all(x["active"] < 2000 and x["after"] == 0 for n in ("smell 30", "smell 100") for x in r[n]),
        "published wiring does run away (so the fix is what helps)":
            all(x["active"] > 7000 for n in ("sugar right", "smell 30") for x in raw[n]),
    }
    for name, passed in checks.items():
        print(("PASS  " if passed else "FAIL  ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
