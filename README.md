# Virtual fruit fly

One fruit fly (*Drosophila melanogaster*) in a live 3D window on an ordinary Windows laptop.
The goal is for its real brain wiring to drive as much of its behaviour as possible.

## Start it

```powershell
.\start.bat
```

opens the walking fly. For the live brain:

```powershell
.\start.bat brain
```

The first run installs what it needs into `%USERPROFILE%\.flysim` (a few minutes) and the
first brain start downloads about 136 MB of wiring data into `data/`.

## Where things stand

| Stage | What | Status |
|---|---|---|
| 1 | Body stands and walks in the window | **done** |
| 2 | Brain runs, known test results reproduced | **done** |
| 3 | Brain connected to the legs | next |
| 4 | Grass, flower, water, needs | |
| 5 | Flight | only when asked for |

## What comes from the brain wiring, and what was added by hand

**From the wiring (stage 2):** everything the brain window shows after a stimulus is
switched on. All 138,639 neurons and 15.1 million connections run, with the equations and
parameters of the [reference model](https://github.com/philshiu/Drosophila_brain_model).
Names and sides come from the
[FlyWire annotations](https://github.com/flyconnectome/flywire_annotations).

**The brain does not drive the body yet.** The walking fly is still scripted.

**Added by hand, brain:**

- Which input neurons a stimulus switches on, and how fast they fire (50-200 Hz).
- The "known job" labels next to the key neurons. They come from published work on real
  flies; the model only says that a neuron fires, not what the fly then does.
- Corrections to 166 of the 429 local neurons in the smell centre, without which any smell
  sets off a self-sustaining storm of about 8,400 neurons. The map's excite/calm labels are
  computer guesses, and here they are very unsure.
  - 16 cells: a lab measurement says calming, the guess said exciting. Sign flipped.
  - 106 cells: no lab evidence that they excite. Treated as calming. **An assumption.**
  - 44 cells: the lab says they do excite. Kept, at a quarter strength. **Hand-tuned.**

  Press O in the brain window to compare with the wiring as published.

**Added by hand, body:**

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

## Brain findings (stage 2)

Mean firing in Hz, left | right, corrected wiring, 3 runs of 1 s each:

| Input | Result |
|---|---|
| LC10a left / right | DNa02 112 \| 0 / 0 \| 60: turn toward the target |
| LC9 left / right | DNp09 58 \| 0 / 0 \| 87, DNg100 on both sides: walk forward |
| LC16 left / right | DNa02 0 \| 17 / 48 \| 2: turn away. MDN (back up) stays weak |
| Looming left / right | DNp01 145 \| 101 / 92 \| 165: escape |
| Sugar (notebook lists) | MN9 59 \| 77 and 28 \| 26: feed |
| Water | MN9 11 \| 30, only at a high input rate (200 Hz) |
| Antenna, JO-C/E | grooming neurons aDN1 0 \| 12, aDN2 0 \| 17 |
| Antenna, JO-F | no grooming neuron fires |

- **Left and right:** the reference notebook and the annotations use opposite names. Every
  cell in the notebook's "right" lists is labelled left in the annotations, and the other way
  round. This project uses the annotation sides everywhere.
- **Notebook lists** were written for map version 630. In version 783, 5 of the 237 listed
  sensory and inhibitory cells are missing and are skipped.
- **The brain is not symmetric.** The same input gives different strengths on the two sides,
  and smell favours the left turning neuron whichever side it comes from. Steering by smell
  will need care.
- A strong smell can echo for up to about a second after it stops, then goes quiet.

## Checks

```powershell
& "$env:USERPROFILE\.flysim\env\Scripts\python.exe" tests\check_stage1.py
```

```powershell
& "$env:USERPROFILE\.flysim\env\Scripts\python.exe" tests\check_stage2.py
```

Stage 1 measures walking. Stage 2 compares the brain spike by spike with the original Brian2
model (recorded in `tests/data`) and re-runs the results above. Each takes about a minute or less.

## Files

- `flysim/body.py`, `walker.py`, `fly.py`, `window.py`: body, walking controller, walking window
- `flysim/build_brain.py`: downloads and prepares the wiring, and marks the corrected cells
- `flysim/brain.py`: the brain simulation
- `flysim/probe.py`: named neuron groups and the experiments
- `flysim/brain_window.py`: the live brain window
- `run.py`, `start.bat`: starting it
