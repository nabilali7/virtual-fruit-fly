# Virtual fruit fly

One fruit fly (*Drosophila melanogaster*) in a live 3D window on an ordinary Windows laptop.
The goal is for its real brain wiring to drive as much of its behaviour as possible.

## Start it

```powershell
.\start.bat
```

opens the fly with its brain connected. Two extra views show only one part:
`.\start.bat brain` (the brain, larger) and `.\start.bat body` (the legs, you drive).

The first run installs what it needs into `%USERPROFILE%\.flysim` (a few minutes) and the
first brain start downloads about 136 MB of wiring data into `data/`.

## Where things stand

| Stage | What | Status |
|---|---|---|
| 1 | Body stands and walks in the window | **done** |
| 2 | Brain runs, known test results reproduced | **done** |
| 3 | Brain connected to the legs | **done** |
| 4 | Grass, flower, water, needs | next |
| 5 | Flight | only when asked for |

## What comes from the brain wiring, and what was added by hand

**From the wiring:** which neurons respond to a sense, and so whether the fly walks, how
fast, which way it turns, and when it backs up. All 138,639 neurons and 15.1 million
connections run, with the equations and parameters of the
[reference model](https://github.com/philshiu/Drosophila_brain_model). Names and sides come
from the [FlyWire annotations](https://github.com/flyconnectome/flywire_annotations).
Cut the brain from the legs (key B) and the fly stops, whatever it senses.

**Added by hand, between brain and legs** (`flysim/link.py`):

- Which descending neurons count and how much: DNp09 and DNg100 for forward speed, MDN for
  backward, DNa02 and DNa01 left minus right for turning. The choice follows published work
  on real flies; the strengths are hand-set. They never change with the sense that is on.
- The legs follow the average firing over about 0.1 s.
- Escape, feeding and grooming neurons are only shown. The body cannot do those yet.

**Added by hand, the urge to wander** (`Urge` in `flysim/creature.py`, key W):

- With nothing to sense, this brain model is silent and the fly would never move. So a random
  nudge goes to the two DNp09 walking neurons, in bouts with pauses. When it comes, how
  strong it is and which side gets more are made up. The rest follows from the wiring, for
  example DNa02 joining in on the stronger side, which adds to the turn.

**Added by hand, brain:**

- The senses are switches for now (keys 1-8): which input neurons each one drives, and how
  fast (50-200 Hz). The fly does not see or taste its world until stage 4.
- The "known job" labels next to the key neurons. They come from published work on real
  flies; the model only says that a neuron fires, not what the fly then does.
- Corrections to 166 of the 429 local neurons in the smell centre, without which any smell
  sets off a self-sustaining storm of about 8,400 neurons. The map's excite/calm labels are
  computer guesses, and here they are very unsure.
  - 16 cells: a lab measurement says calming, the guess said exciting. Sign flipped.
  - 106 cells: no lab evidence that they excite. Treated as calming. **An assumption.**
  - 44 cells: the lab says they do excite. Kept, at a quarter strength. **Hand-tuned.**

  Press O in the brain-only window to compare with the wiring as published.

**Added by hand, body:**

- In the body-only view, the demo tour is a fixed script and the arrow keys are you driving.
- The walking controller (`flysim/walker.py`) stands in for the nerve cord, which the brain
  map does not include. It takes only a speed and a turn. Its rhythm, tripod pattern,
  turning rule, step timing and speed calibration are hand-made. Small turning steps get a
  head start because the soft legs swallow about 0.4 mm of every stride.
- Foot grip switches on when a foot is planted and off when it swings. Real flies do
  something similar, but the switching here is by the clock, not by feel.

**From measurements of real flies, by way of
[FlyGym / NeuroMechFly](https://github.com/NeLy-EPFL/flygym):** the body shape and the leg
path of a single step.

**From physics (MuJoCo):** all movement of the body. The controller sets only leg motors and
foot grip. Without friction the fly steps but gets nowhere.

## Known limits

- The feet slip a little (about 1-5 mm/s while planted, more at higher speeds).
- Top speed is about 24 mm/s; the target range was 10-30.
- The legs do not react to obstacles yet. That matters once there is grass.
- The wings and head do not move.

## What the fly does (stage 3)

Measured on the body, 3 runs each, urge to wander off:

| Sense | Walking | Turning |
|---|---|---|
| nothing | stands still | none |
| target left / right (LC10a) | about 5 mm/s | 140 deg/s left / 70 right: toward it |
| LC9, both sides | about 18 mm/s | drifts left, 25-45 deg/s |
| close object left / right (LC16) | 0 / 4 mm/s | 50 right / 65 left: away from it |
| close object, both sides | backs up, about 4 mm/s | little |
| looming left / right | slow, 2 forward / 1 back | 40 right / 40 left: away from it |

The left-right differences come from the wiring map, which is not symmetric.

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

```powershell
& "$env:USERPROFILE\.flysim\env\Scripts\python.exe" tests\check_stage3.py
```

Stage 1 measures walking. Stage 2 compares the brain spike by spike with the original Brian2
model (recorded in `tests/data`) and re-runs the results above.
Stage 3 switches senses on and measures the body, with the wiring cut as a control. Each takes about a minute or less.

## Files

- `flysim/body.py`, `walker.py`, `fly.py`, `window.py`: body, walking controller, walking window
- `flysim/build_brain.py`: downloads and prepares the wiring, and marks the corrected cells
- `flysim/brain.py`: the brain simulation
- `flysim/probe.py`: named neuron groups and the experiments
- `flysim/brain_window.py`: the live brain window
- `flysim/link.py`: descending neurons to walking speed and turn
- `flysim/creature.py`: brain and body running together, and the urge to wander
- `flysim/live_window.py`: the main window
- `run.py`, `start.bat`: starting it
