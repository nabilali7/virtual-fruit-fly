"""Stage 5 checks: flying. Is it the brain that starts, steers and ends a flight?
Run from the project folder with the launcher's Python:
  %USERPROFILE%\\.flysim\\env\\Scripts\\python.exe tests\\check_stage5.py   (about a minute)"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CALM = dict(hunger=0.1, thirst=0.1, tired=0.0)
AWAY = (-60, 0, 180)  # open floor, facing away from the plants
# name: start (x, y, heading), needs, seconds, extras
SCENES = {
    "no shadow": (AWAY, CALM, 3, {}),
    "shadow left": (AWAY, CALM, 5, dict(shadow="left")),
    "shadow right": (AWAY, CALM, 5, dict(shadow="right")),
    "shadow, looming cells cut off": (AWAY, CALM, 3, dict(shadow="left", cut=("looming",))),
    "take-off key": (AWAY, CALM, 7, dict(key=True)),
    "in the air, target left": (AWAY, CALM, 1.6, dict(key=True, air=("LC10a", "left", 100))),
    "in the air, target right": (AWAY, CALM, 1.6, dict(key=True, air=("LC10a", "right", 100))),
    "landing cells cut off": (AWAY, CALM, 7.5, dict(key=True, cut=("LPLC4",))),
    "brain cut in the air": (AWAY, CALM, 3, dict(key=True, drop=1.2)),
    "hungry, far from the flower": ((-35, -10, 20), dict(CALM, hunger=.8), 10, dict(key=True)),
    "a minute alone": ((0, 0, 0), None, 60, dict(wander=True)),
}
_c = None


def play(job):
    global _c
    from flysim.creature import Creature
    from flysim.probe import group
    if _c is None:
        _c = Creature(world=True)
    c, (name, seed) = _c, job
    (x, y, deg), needs, seconds, extra = SCENES[name]
    b, f = c.fly.body, c.flight
    c.brain.use(True)
    for g in extra.get("cut", ()):  # these cells still fire, but nothing passes on
        c.brain.gain[group(c.brain, g, None)] = 0
    c.connected, c.can_fly, c.wander, c.stimuli = True, True, extra.get("wander", False), {}
    c.reset(seed)
    b.place(x, y, np.radians(deg))
    c.last = b.position()
    if needs:
        c.needs.set(**needs)
    if "shadow" in extra:
        c.things.cast_shadow(extra["shadow"])
    if "key" in extra:
        c.fly_now()
    top = yaw = air = eat = drink = far = 0.0
    lowest, flights, first, h, bumps = 1.0, 0, None, b.heading(), 0
    for k in range(round(seconds / 0.01)):
        if "drop" in extra and k == extra["drop"] * 100:
            c.connected, height = False, f.height
        was = f.mode
        c.step()
        if "air" in extra and f.mode == "air":
            c.stimuli = {0: extra["air"]}
        if f.mode == "jump" and was == "ground" and first is None:
            first = k / 100
        h2 = b.heading()
        if f.mode in ("jump", "air"):
            yaw += (h2 - h + np.pi) % (2 * np.pi) - np.pi
        h = h2
        top, air, far = max(top, f.height), air + f.flying / 100, max(far, np.hypot(*b.position()[:2]))
        lowest = min(lowest, b.upright())
        bumps += f.flying and f.mode == "air" and b.body_touching_ground()
        eat, drink = eat + c.eating / 100, drink + c.drinking / 100
    return dict(flights=f.flights, first=first, top=top, yaw=float(np.degrees(yaw)), air=air, mode=f.mode,
                end=f.height, lowest=lowest, upright=b.upright(), rescues=c.rescues, eat=eat, drink=drink,
                far=far, bumps=int(bumps), ok=bool(np.isfinite(b.data.qpos).all()))


def main():
    jobs = [(n, s) for n in SCENES for s in (1, 2, 3)]
    jobs += [("a minute alone", s) for s in (4,)]
    jobs.sort(key=lambda j: -SCENES[j[0]][2])
    with ProcessPoolExecutor(4) as pool:
        r = dict(zip(jobs, pool.map(play, jobs)))
    print(f"{'scene':31}flights   top mm          turned in air deg   in air s        ends        eats s")
    for n in SCENES:
        x = [v for k, v in r.items() if k[0] == n]
        print(f"{n:31}" + " ".join(str(i["flights"]) for i in x).ljust(10)
              + " ".join(f"{i['top']:4.0f}" for i in x).ljust(16) + " ".join(f"{i['yaw']:5.0f}" for i in x).ljust(20)
              + " ".join(f"{i['air']:4.1f}" for i in x).ljust(16) + " ".join(i["mode"][:3] for i in x).ljust(12)
              + " ".join(f"{i['eat']:.1f}" for i in x))
    alone = [v for k, v in r.items() if k[0] == "a minute alone"]
    print("alone: furthest mm", *(round(v["far"]) for v in alone), " rescues", *(v["rescues"] for v in alone),
          " body bumps in the air", *(v["bumps"] for v in alone), " drinks s", *(f"{v['drink']:.1f}" for v in alone))

    def every(name, test):
        return all(test(v) for k, v in r.items() if k[0] == name)

    def landed(x):
        return x["flights"] == 1 and x["mode"] == "ground" and x["end"] < 1 and x["upright"] > .9

    checks = {
        "no shadow, no key: stays on the ground": every("no shadow", lambda x: x["flights"] == 0),
        "shadow: jumps and flies off within 0.7 s, then lands on its feet":
            all(every(f"shadow {s}", lambda x: landed(x) and x["first"] < .7 and x["top"] > 5) for s in ("left", "right")),
        "control: looming cells cut from the brain -> no jump":
            every("shadow, looming cells cut off", lambda x: x["flights"] == 0),
        "take-off key: flies and lands on its feet": every("take-off key", landed),
        "steering: turns toward a target on either side":
            every("in the air, target left", lambda x: x["yaw"] > 40) and every("in the air, target right", lambda x: x["yaw"] < -40),
        "control: landing cells cut from the brain -> keeps hovering, never lands":
            every("landing cells cut off", lambda x: x["mode"] == "air" and .5 < x["end"] < 6),
        "brain cut in the air: falls down": every("brain cut in the air", lambda x: x["top"] > 8 and x["end"] < 1.5),
        "hungry and far: flies, lands near the flower and eats":
            every("hungry, far from the flower", lambda x: x["flights"] >= 1 and x["eat"] > 1),
        "a minute alone: flies by itself, comes back, eats":
            all(v["flights"] >= 1 and v["eat"] > 1 and v["mode"] is not None and v["far"] < 220 for v in alone),
        "a minute alone: never needs rescuing": all(v["rescues"] == 0 for v in alone),
        "physics stays stable": all(v["ok"] for v in r.values()),
    }
    for name, passed in checks.items():
        print(("PASS  " if passed else "FAIL  ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
