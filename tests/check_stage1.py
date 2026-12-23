"""Stage 1 checks. Run from the project folder with the launcher's Python:
  %USERPROFILE%\\.flysim\\env\\Scripts\\python.exe tests\\check_stage1.py   (under a minute)"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flysim.fly import Fly  # noqa: E402


def record(speed, turn, seconds=1.0, settle=0.4, **options):
    """Walk at one command and measure what the body really does."""
    f = Fly(**options)
    b, d, dt = f.body, f.body.data, 0.001
    f.command(speed, turn)
    f.advance(settle)
    p0, h0 = b.position(), b.heading()
    feet, yaw, z, up, slip, fell = [], [], [], [], [], False
    prev = d.xpos[b.foot_bodies, :2].copy()
    for _ in range(round(seconds / dt)):
        f.advance(dt)
        c = b.ground_contacts()
        x = d.xpos[b.foot_bodies, :2].copy()
        slip += list(np.linalg.norm(x - prev, axis=1)[c & (f.walker.grip > 0)] / dt)
        prev = x
        feet.append(c); yaw.append(b.heading()); z.append(b.position()[2]); up.append(b.upright())
        fell |= b.body_touching_ground()
    move = (b.position() - p0) / seconds
    feet = np.array(feet)
    # stance = unbroken ground contact, ignoring flickers shorter than 5 ms
    stances = []
    for leg in feet.T:
        run = 0
        for i, c in enumerate(leg):
            if c or leg[i:i + 5].any() and run:
                run += 1
            else:
                if run > 5:
                    stances.append(run)
                run = 0
    # Step timing of each leg relative to the left front one, from real ground contact.
    # (Contact overlap alone is misleading: slow walkers keep most feet down.)
    # Worst error against a perfect tripod, as a fraction of a cycle: 0 perfect, 0.5 worst.
    tripod = np.nan
    if f.walker.freq:
        t = np.arange(len(feet)) * dt
        wave = np.exp(-2j * np.pi * f.walker.freq * t)
        timing = np.angle(((feet - feet.mean(0)) * wave[:, None]).sum(0)) / (2 * np.pi)
        lag = timing - timing[0] - np.array([0, .5, 0, .5, 0, .5])
        tripod = float(np.abs((lag + .5) % 1 - .5).max())
    return dict(cmd=(speed, turn), v=move[0] * np.cos(h0) + move[1] * np.sin(h0),
                net=float(np.hypot(*move[:2])),
                yaw=float(np.degrees(np.unwrap(yaw)[-1] - h0) / seconds),
                zmin=min(z), zmax=max(z), up=min(up), slip=float(np.mean(slip)) if slip else 0.0,
                stance=float(np.median(stances)) if stances else np.nan, tripod=tripod,
                feet=float(feet.sum(1).mean()), fell=fell, ok=f.is_ok())


def stop_and_go():
    f = Fly()
    for speed, turn in [(20, 0), (0, 0), (-6, 0), (15, 1), (15, -1), (0, 0), (25, 0), (0, 0)]:
        f.command(speed, turn)
        f.advance(0.35)
        if not f.is_ok():
            return False, 0.0
    f.advance(0.2)
    p = f.body.position()
    f.advance(0.3)
    return bool(f.body.ground_contacts().all()), float(np.linalg.norm(f.body.position() - p))


def main():
    with ProcessPoolExecutor(4) as pool:
        stand = pool.submit(record, 0, 0)
        walks = [pool.submit(record, v, 0) for v in (5, 10, 15, 20, 25)]
        back = pool.submit(record, -6, 0)
        left, right = pool.submit(record, 12, .5), pool.submit(record, 12, -.5)
        spin = pool.submit(record, 0, .8)
        ice = pool.submit(record, 15, 0, friction=0.0)
        sg = pool.submit(stop_and_go)
        stand, back, left, right, spin, ice = (x.result() for x in (stand, back, left, right, spin, ice))
        walks = [w.result() for w in walks]
        planted, drift = sg.result()
    print("  command      speed  yaw/s  stance  timing  feet  slip   height      level")
    for name, r in [("stand", stand), *(("walk", w) for w in walks), ("back", back),
                    ("left", left), ("right", right), ("spin", spin), ("no friction", ice)]:
        print(f"  {name:11} {r['v']:6.1f} {r['yaw']:6.0f} {r['stance']:6.0f}ms {r['tripod']:6.2f} "
              f"{r['feet']:5.1f} {r['slip']:5.1f}  {r['zmin']:.2f}-{r['zmax']:.2f}  {r['up']:.2f}"
              f"   asked {r['cmd']}")
    v, s = [w["v"] for w in walks], [w["stance"] for w in walks]
    everyone = [stand, *walks, back, left, right, spin]
    checks = {
        "stands still on six feet": stand["feet"] > 5.9 and stand["net"] < 0.5,
        "never falls or drags its belly": all(r["ok"] and not r["fell"] and r["up"] > .8 for r in everyone),
        "real speed within 25% of asked": all(abs(w["v"] - w["cmd"][0]) < .25 * w["cmd"][0] for w in walks),
        "covers 10-20+ mm/s": v[1] > 8 and v[-1] > 20,
        "faster = shorter ground contact": all(a > b for a, b in zip(s, s[1:])),
        "tripod timing (within 12% of a cycle)": all(w["tripod"] < .12 for w in walks),
        "straight within 15 deg/s": all(abs(w["yaw"]) < 15 for w in walks),
        "turns left and right": left["yaw"] > 40 and right["yaw"] < -40,
        "turns on the spot": spin["yaw"] > 40 and spin["net"] < 5,
        "backs up": back["v"] < -3,
        "legs do the moving (stuck without friction)": ice["net"] < .25 * walks[2]["net"],
        "stops, starts, reverses without falling": planted and drift < .1,
    }
    for name, passed in checks.items():
        print(("PASS  " if passed else "FAIL  ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
