"""Stage 4 checks: do the plants, senses and needs change what the fly does?
Run from the project folder with the launcher's Python:
  %USERPROFILE%\\.flysim\\env\\Scripts\\python.exe tests\\check_stage4.py   (about a minute)"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FLOWER, WATER = (17, 9), (9, -15)
CALM = dict(hunger=0.1, thirst=0.1, tired=0.0)
# name: (start x, y, heading in degrees), needs, seconds, extras
SCENES = {
    "hungry": ((0, 0, 0), dict(CALM, hunger=.8), 9, {}),
    "hungry, target cells cut off": ((0, 0, 0), dict(CALM, hunger=.8), 9, dict(cut=("LC10a", "LC9"), smell=False)),
    "not hungry": ((0, 0, 0), CALM, 9, dict(smell=False)),
    "thirsty": ((0, 0, 0), dict(CALM, thirst=.8), 11, {}),
    "on nectar, hungry": ((*FLOWER, 0), dict(CALM, hunger=.8), 3, {}),
    "on nectar, full": ((*FLOWER, 0), CALM, 3, dict(smell=False)),
    "on nectar, sugar cells cut off": ((*FLOWER, 0), dict(CALM, hunger=.8), 3, dict(cut=("neu_sugar",))),
    "crumb dropped": ((-20, 0, 180), dict(CALM, hunger=.8), 10, dict(crumb=True)),
    "tired": ((0, 0, 180), dict(CALM, tired=.95), 5, dict(wander=True)),
    "shadow left": ((-30, 0, 180), CALM, 1.5, dict(shadow="left")),
    "shadow right": ((-30, 0, 180), CALM, 1.5, dict(shadow="right")),
    "no shadow": ((-30, 0, 180), CALM, 1.5, {}),
    "through grass": ((3, -4, 0), CALM, 4, dict(force=[("LC9", None, 60)])),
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
    b, d = c.fly.body, c.fly.body.data
    c.brain.use(True)
    for g in extra.get("cut", ()):  # these cells still fire, but nothing passes on
        c.brain.gain[group(c.brain, g, None)] = 0
    c.wander, c.senses.smell_on = extra.get("wander", False), extra.get("smell", True)
    c.stimuli = dict(enumerate(extra.get("force", [])))
    c.can_fly = False  # stage 5 has its own checks
    c.reset(seed)
    b.place(x, y, np.radians(deg))
    if x == FLOWER[0]:
        d.qpos[b.model.jnt_qposadr[[j for j in range(b.model.njnt) if b.model.jnt_type[j] == 0][0]] + 2] += 0.45
    if needs:
        c.needs.set(**needs)
    if "shadow" in extra:
        c.things.cast_shadow(extra["shadow"])
    if "crumb" in extra:
        c.drop_food()
    c.last = b.position()
    yaw = travel = far = bend = mouth = eat = drink = 0.0
    fell, height, start, h, blades = False, 0.0, b.position(), b.heading(), []
    grass = [b.model.body(f"grass{k}_{p}").id for k in range(6) for p in range(2)]
    for k in range(round(seconds / 0.01)):
        before = b.position()
        c.step()
        now, h2 = b.position(), b.heading()
        yaw += (h2 - h + np.pi) % (2 * np.pi) - np.pi
        travel += np.hypot(*(now - before)[:2])
        far, height = max(far, np.hypot(*now[:2])), max(height, now[2])
        mouth, eat, drink = max(mouth, c.link.mouth), eat + c.eating / 100, drink + c.drinking / 100
        blades.append(np.degrees(np.arccos(np.clip(d.xmat[grass, 8], -1, 1))).max())
        fell |= b.upright() < 0.3
        h = h2
    return dict(yaw=float(np.degrees(yaw)), travel=travel, far=far, mouth=mouth, eat=eat, drink=drink,
                fell=fell, height=height, bend=max(blades), bend_end=blades[-1],
                crumb=float(c.things.crumb_left.max()), needs=dict(c.needs.level),
                net=float(np.hypot(*(b.position() - start)[:2])))


def main():
    jobs = [(n, s) for n in SCENES for s in ((1, 2, 3) if n not in ("tired", "no shadow") else (1,))]
    jobs.sort(key=lambda j: -SCENES[j[0]][2])  # longest first, so the cores finish together
    with ProcessPoolExecutor(4) as pool:
        r = dict(zip(jobs, pool.map(play, jobs)))
    print(f"{'scene':31}travelled mm       turned deg          ate s          drank s        mouth  fell")
    for n in SCENES:
        x = [v for k, v in r.items() if k[0] == n]
        cells = [" ".join(f"{i[key]:{fmt}}" for i in x) for key, fmt in
                 (("travel", "5.0f"), ("yaw", "5.0f"), ("eat", "4.1f"), ("drink", "4.1f"), ("mouth", "3.1f"))]
        print(f"{n:31}{cells[0]:19}{cells[1]:20}{cells[2]:15}{cells[3]:15}{cells[4]:13}{sum(i['fell'] for i in x)}")

    def every(name, test):
        return all(test(v) for k, v in r.items() if k[0] == name)

    print("a minute alone, furthest from the start (mm):",
          *(round(v["far"]) for k, v in r.items() if k[0] == "a minute alone"))
    checks = {
        "hungry: goes to the flower and eats": every("hungry", lambda x: x["eat"] > 1),
        "flower: it stands higher on it": every("on nectar, hungry", lambda x: x["height"] > 1.2),
        "not hungry: no trip to the flower": every("not hungry", lambda x: x["eat"] == 0 and x["net"] < 3),
        "control: target cells cut from the brain -> no trip":
            every("hungry, target cells cut off", lambda x: x["eat"] == 0 and x["net"] < 3),
        "on nectar: eats if hungry, not if full": every("on nectar, hungry", lambda x: x["eat"] > 1)
            and every("on nectar, full", lambda x: x["mouth"] < .1),
        "control: sugar cells cut from the brain -> mouth stays in":
            every("on nectar, sugar cells cut off", lambda x: x["mouth"] < .1),
        "thirsty: goes to the water and drinks": every("thirsty", lambda x: x["drink"] > 1),
        "dropped crumb: finds it and eats from it": every("crumb dropped", lambda x: x["crumb"] < .8),
        "tired: rests although the urge to wander is on, and recovers":
            every("tired", lambda x: x["travel"] < 5 and x["needs"]["tired"] < .8),
        "shadow: turns away from the side it comes from": every("shadow left", lambda x: x["yaw"] < -5)
            and every("shadow right", lambda x: x["yaw"] > 5) and every("no shadow", lambda x: abs(x["yaw"]) < 3),
        "grass: bends when pushed and springs back":
            every("through grass", lambda x: x["bend"] > 25 and x["bend_end"] < 20),
        "a minute alone: eats, drinks, stays near the plants":
            every("a minute alone", lambda x: x["eat"] > 1 and x["drink"] > 1 and x["far"] < 70),
        "never falls": not any(x["fell"] for x in r.values()),
    }
    for name, passed in checks.items():
        print(("PASS  " if passed else "FAIL  ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
