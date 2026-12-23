"""Stage 3 checks: does switching on a sense make the body do the right thing?
Run from the project folder with the launcher's Python:
  %USERPROFILE%\\.flysim\\env\\Scripts\\python.exe tests\\check_stage3.py   (about a minute)"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

L, R = "left", "right"
SENSES = {
    "nothing": [], "target left": [("LC10a", L, 100)], "target right": [("LC10a", R, 100)],
    "LC9 both": [("LC9", None, 100)], "LC16 left": [("LC16", L, 100)],
    "LC16 right": [("LC16", R, 100)], "LC16 both": [("LC16", None, 100)],
    "looming left": [("looming", L, 100)], "looming right": [("looming", R, 100)],
}
_c = None


def walk(job):
    """Switch a sense on for 2 s and measure the body. Returns forward mm/s and turning deg/s."""
    global _c
    from flysim.creature import Creature
    if _c is None:
        _c = Creature()
    c, (name, how, seed) = _c, job
    c.connected, c.wander = how != "legs cut", how.startswith("wander")
    c.brain.use(True)
    if how == "input cells cut off":  # they still fire, but nothing passes on to the brain
        for g, s, _ in SENSES[name]:
            from flysim.probe import group
            c.brain.gain[group(c.brain, g, s)] = 0
    c.reset(seed)
    c.stimuli = dict(enumerate(SENSES[name]))
    b, seconds = c.fly.body, 6.0 if c.wander else 1.6
    for _ in range(0 if c.wander else 40):
        c.step()
    p, h = b.position(), b.heading()
    forward = yaw = lefts = rights = 0.0
    moving, fell, start = [], False, time.perf_counter()
    for _ in range(round(seconds / 0.01)):
        c.step()
        q, k = b.position(), b.heading()
        d = (k - h + np.pi) % (2 * np.pi) - np.pi
        yaw, lefts, rights = yaw + d, lefts + max(d, 0), rights - min(d, 0)
        forward += (q - p)[0] * np.cos(k) + (q - p)[1] * np.sin(k)
        moving.append(abs(c.link.speed) > 1)
        fell |= b.body_touching_ground() or not c.fly.is_ok()
        p, h = q, k
    return dict(v=forward / seconds, yaw=float(np.degrees(yaw)) / seconds, fell=fell,
                pace=seconds / (time.perf_counter() - start), moving=float(np.mean(moving)),
                lefts=float(np.degrees(lefts)), rights=float(np.degrees(rights)))


def main():
    jobs = [(n, "normal", s) for n in SENSES for s in (1, 2, 3)]
    jobs += [("target left", how, 1) for how in ("legs cut", "input cells cut off")]
    jobs += [("nothing", "wander", s) for s in (1, 2, 3)]
    with ProcessPoolExecutor(4) as pool:
        r = dict(zip(jobs, pool.map(walk, jobs)))
    print(f"{'sense':14}{'condition':22}forward mm/s        turning deg/s (+ = left)")
    for n, how in dict.fromkeys((n, h) for n, h, _ in jobs):
        x = [v for k, v in r.items() if k[:2] == (n, how)]
        print(f"{n:14}{how:22}" + " ".join(f"{i['v']:5.1f}" for i in x).ljust(20)
              + " ".join(f"{i['yaw']:5.0f}" for i in x))

    def all_runs(name, test, how="normal"):
        return all(test(v) for k, v in r.items() if k[:2] == (name, how))

    cut = [r["target left", h, 1] for h in ("legs cut", "input cells cut off")]
    checks = {
        "no input: stands still": all_runs("nothing", lambda x: abs(x["v"]) < .5 and abs(x["yaw"]) < 3),
        "target: walks and turns toward it": all_runs("target left", lambda x: x["v"] > 2 and x["yaw"] > 40)
            and all_runs("target right", lambda x: x["v"] > 2 and x["yaw"] < -30),
        "LC9: walks forward": all_runs("LC9 both", lambda x: x["v"] > 10),
        "LC16 one side: turns away": all_runs("LC16 left", lambda x: x["yaw"] < -10)
            and all_runs("LC16 right", lambda x: x["yaw"] > 20),
        "LC16 both sides: backs up": all_runs("LC16 both", lambda x: x["v"] < -1),
        "looming: turns away": all_runs("looming left", lambda x: x["yaw"] < -10)
            and all_runs("looming right", lambda x: x["yaw"] > 10),
        "control: brain cut from legs, or input cells cut from brain -> no movement":
            all(abs(x["v"]) < .5 and abs(x["yaw"]) < 3 for x in cut),
        "wander: walks in bouts with pauses, turns both ways":
            all_runs("nothing", lambda x: x["v"] > 2 and .3 < x["moving"] < .98
                     and min(x["lefts"], x["rights"]) > 15, "wander"),
        "never falls": not any(x["fell"] for x in r.values()),
    }
    for name, passed in checks.items():
        print(("PASS  " if passed else "FAIL  ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
