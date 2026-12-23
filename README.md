# Virtual fruit fly

One fruit fly (*Drosophila melanogaster*) in a live 3D window on an ordinary Windows laptop.
The goal is for its real brain wiring to drive as much of its behaviour as possible.

## Start it

```powershell
.\start.bat
```

The first run installs what it needs (a few minutes). After that it opens in seconds.

## Where things stand

| Stage | What | Status |
|---|---|---|
| 1 | Body stands and walks in the window | **done** |
| 2 | Brain runs, known test results reproduced | next |
| 3 | Brain connected to the legs | |
| 4 | Grass, flower, water, needs | |
| 5 | Flight | only when asked for |

## What comes from the brain wiring, and what was added by hand

**From the wiring: nothing yet.** The brain is not connected in stage 1.

**Added by hand:**

- The demo tour (stand, walk, turn, back up) is a fixed script.
- The arrow keys: that is you driving.
- The walking controller (`flysim/walker.py`) stands in for the nerve cord, which the brain
  map does not include. It takes only a speed and a turn. Its rhythm, tripod pattern,
  turning rule, step timing and speed calibration are hand-made.
- Foot grip switches on when a foot is planted and off when it swings. Real flies do
  something similar, but the switching here is by the clock, not by feel.

**From measurements of real flies, by way of
[FlyGym / NeuroMechFly](https://github.com/NeLy-EPFL/flygym):** the body shape and the leg
path of a single step.

**From physics (MuJoCo):** all movement of the body. The controller sets only leg motors and
foot grip. Without friction the fly steps but gets nowhere.

## Known limits of stage 1

- The feet slip a little (about 1-5 mm/s while planted, more at higher speeds).
- Top speed is about 24 mm/s; the target range was 10-30.
- The legs do not react to obstacles yet. That matters once there is grass.
- The wings and head do not move.

## Checks

```powershell
.venv\Scripts\python.exe tests\check_stage1.py
```

Measures speed, turning, step timing, ground contact, slip and falls. Takes well under a minute.

## Files

- `flysim/body.py`: body, ground, light, contact
- `flysim/walker.py`: walking controller
- `flysim/fly.py`: body and controller stepped together
- `flysim/window.py`: window, keys, camera, info panel
- `run.py`, `start.bat`: starting it
