# Virtual fruit fly

One fruit fly (*Drosophila melanogaster*) in a live 3D window on an ordinary Windows laptop.
The goal is for its real brain wiring to drive as much of its behaviour as possible.

![The virtual fruit fly on a pink flower, its mouth in the yellow nectar](pictures/eating.jpg)

**More pictures and how it works, in short:** [nabilali.dev](https://www.nabilali.dev/projects/virtual-fruit-fly)

## Set it up

**Windows only.** It has been tested on one Windows 11 laptop (Intel i7-13620H, 16 GB of memory,
NVIDIA RTX 4060). It does not run on Mac or Linux, and there are no plans for that.

You need about 1.3 GB of free disk space and an internet connection for the first start.

1. **Install Python** 3.14 (64-bit) from [python.org](https://www.python.org/downloads/windows/).
   3.12 and 3.13 should work too, but are untested. Already have one of these? Skip this step.
2. **Download the fly:** on this page click the green **Code** button, then **Download ZIP**.
3. **Unzip it:** right-click the ZIP and choose **Extract All**. Do not start it from inside the ZIP.
4. **Double-click `start.bat`** in the unzipped folder. Windows may warn about a file from the
   internet; if you are happy to run it, click **More info**, then **Run anyway**.

The first start takes about 4 minutes, depending on your internet: it installs what it needs and downloads the brain wiring
(about 136 MB). After that it starts in seconds.

## Play with it

The fly starts out hungry, so it goes to the flower. Then it lives its own life.

| Key | What it does |
|---|---|
| **X** | cast a shadow: it jumps and flies off |
| **T** | make it take off |
| **F** | drop food |
| **N** | make it hungry and thirsty now |
| **W** | urge to wander on / off |
| **B** | cut the brain from the body, or reconnect it |
| **Space**, **-**, **=** | pause, slower, faster (slow motion shows the wing beats) |
| **R** | reset |
| **H** | show all keys |

Drag to look around, scroll to zoom.

| A shadow falls over it, so it jumps | Its brain at that moment |
|---|---|
| ![The fly in the air above a dark shadow, wings spread](pictures/escaping.jpg) | ![The fly's brain as a cloud of dots, about 1,200 of them lit up](pictures/brain.jpg) |

Every dot is a nerve cell at its real place. The bright ones are firing.

Two extra views show only one part. In a terminal in this folder: `.\start.bat brain` (the brain,
larger) or `.\start.bat body` (the legs, you drive with the arrow keys).

## If something goes wrong

- **"Python was not found":** do step 1, then double-click `start.bat` again.
- **The fly moves in slow motion:** the PC cannot keep up. Close games and other heavy programs.
  "Time flow" in the top left panel shows the speed; 1.00x is real time.
- **Remove it:** delete the unzipped folder and the folder `.flysim` in your user folder.

## Where things stand

| Stage | What | Status |
|---|---|---|
| 1 | Body stands and walks in the window | **done** |
| 2 | Brain runs, known test results reproduced | **done** |
| 3 | Brain connected to the legs | **done** |
| 4 | Grass, flower, water, senses, needs | **done** |
| 5 | Flight | **done** |

## What comes from the brain wiring, and what was added by hand

**From the wiring:** which neurons respond to a sense, and so whether the fly walks, how
fast, which way it turns, when it backs up, and whether its mouth comes out.
In flight: that a shadow makes it jump, which way it steers, and when it puts its legs out to land.
All 138,639 neurons and 15.1 million connections run, with the equations and parameters of the
[reference model](https://github.com/philshiu/Drosophila_brain_model). Names and sides come
from the [FlyWire annotations](https://github.com/flyconnectome/flywire_annotations).
Cut the brain from the legs (key B) and the fly stops, whatever it senses.

**Added by hand, between brain and legs** (`flysim/link.py`):

- Which descending neurons count and how much: DNp09 and DNg100 for forward speed, MDN for
  backward, DNa02 and DNa01 left minus right for turning. The choice follows published work
  on real flies; the strengths are hand-set. They never change with the sense that is on.
- The legs follow the average firing over about 0.1 s.
- The mouth comes out when the feeding neuron MN9 fires on both sides. One side alone is
  ignored, because a target on the right also fires the left MN9.
- The legs hold still while the mouth is out. Real flies stop to feed, but the wiring alone
  does not do it here.
- Grooming neurons are only shown. The body cannot do that.

**Added by hand, flight** (`flysim/flight.py`, `flysim/air.py`):

- Which neurons count, chosen from published work on real flies: DNp01 (jump), DNb01, DNa04
  and DNa15 (steer), DNp07 and DNp10 (land). The firing levels that count are hand-set.
- **Wing beats are drawn, not simulated.** The physics gets the average force of a beat, at
  most twice the body weight. The body still moves only through forces.
- Balance in the air. Real flies use their halteres and nerve cord, which are not in the map.
- Flying speed, height, how long a flight lasts, and stopping above food or water it wants.
- The jump: the legs give only a small push, the wings do most of the work. In real flies
  the legs do more.
- "Ground close below" fires the LPLC4 cells. That these stand for the ground is my choice;
  that they set off the landing neurons is the wiring.
- The urge to take off now and then, and key T: a nudge to both DNp11 neurons. In the air the
  urge nudges DNb01, and leans towards home.

**Added by hand, the senses** (`flysim/senses.py`). There is no working eye, tongue or nose.
The program looks up where things are and fires the input neurons a real one would. All
strengths, angles and distances are made up. What the fly then does is up to the wiring.

| In the world | Input neurons |
|---|---|
| Flower, crumb or water it needs, within 60 mm | LC10a on the side it is on; LC9 when it is ahead |
| Grass stem within 4 mm (12 mm in flight) | LC16 on that side (LPLC2 in flight) |
| Ground close, when coming down | LPLC4 on both sides |
| Grass touching the head | eye bristles on that side |
| Shadow | looming cells, stronger on one side |
| Feet or mouth in nectar, crumb, water | the mouth's sugar or water cells |
| Smell of nectar | smell cells, slightly stronger in the nearer antenna |

- **LC9 for "it is ahead" is a stand-in.** In the brain these cells make the fly walk; that
  they signal food ahead is my choice.
- Feet use the mouth's taste cells, because the path from the feet runs through the nerve
  cord, which the map does not include.
- Smell adds some walking and a pull to the left. It does not guide the fly to the flower.

**Added by hand, the needs** (`Needs` in `flysim/senses.py`):

- Hunger, thirst and tiredness are three numbers that rise and fall, much faster than in a
  real fly. The brain model has no such states.
- They work only by switching senses. A fly that is not hungry gets no signal from seeing or
  tasting food. A tired fly ignores food, water and smell, and loses the urge to wander.
  Which of two needs comes first is a simple comparison.

**Added by hand, the urge to wander** (`Urge` in `flysim/creature.py`, key W):

- With nothing to sense, this brain model is silent and the fly would never move. So a random
  nudge goes to the two DNp09 walking neurons, in bouts with pauses. When it comes, how
  strong it is and which side gets more are made up. The rest follows from the wiring, for
  example DNa02 joining in on the stronger side, which adds to the turn.
- More than 30 mm from the start, the nudge leans towards home so the fly stays near the plants.
- It stops while the fly has something to go to, eats, drinks or rests.

**Added by hand, brain:**

- Keys 1-8 force a sense on by hand: which input neurons each drives, and how fast (50-200 Hz).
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
- The mouth's two joints and motors. FlyGym's mouth is rigid.
- A fly that lies on its back for 2 s is set on its feet again. It has not happened in the
  checks, but it cannot right itself.
- Foot grip switches on when a foot is planted and off when it swings. Real flies do
  something similar, but the switching here is by the clock, not by feel.

**From measurements of real flies, by way of
[FlyGym / NeuroMechFly](https://github.com/NeLy-EPFL/flygym):** the body shape and the leg
path of a single step.

**From physics (MuJoCo):** all movement of the body. The controller sets only leg motors and
foot grip. Without friction the fly steps but gets nowhere. Grass bends because the body pushes it.

## Known limits

- It runs at real time with little to spare (about 1.3x without a window). With a heavy
  game open the fly may move in slow motion; the panel's "Time flow" shows it.
- The feet slip a little (about 1-5 mm/s while planted, more at higher speeds).
- Top speed is about 24 mm/s; the target range was 10-30.
- The legs do not react to obstacles. The grass is soft enough to be pushed over; stiffer
  blades tripped the fly.
- The head does not move. The wings fold out only to fly.
- Water and nectar never run out. Crumbs do. Water, nectar and crumbs cannot be bumped into.

## Flying (stage 5)

Three runs each (four for the last one):

| Situation | What happened |
|---|---|
| Shadow from left / right | jumps within 0.7 s, veers 75 right / 90 left: away; lands on its feet |
| Shadow, looming cells cut off from the brain | no jump |
| Key T | flies about 5 s, lands on its feet |
| Target on the left / right while flying | turns toward it |
| Landing cells cut off from the brain | keeps hovering just above the ground |
| Brain cut off in the air (key B) | falls down |
| Hungry, 55 mm from the flower, sent up with T | flies there, lands, eats |
| A minute alone, urge on | flies 2-4 times, stays within 100 mm, eats, drinks |

## Life in the little world (stage 4)

Measured with flying switched off. Three runs each, urge to wander off unless noted:

| Situation | What happened |
|---|---|
| Hungry | walks to the flower, climbs on, eats until full |
| Hungry, target cells cut off from the brain | does not go |
| Not hungry | does not go |
| On nectar: hungry / full | eats / mouth stays in |
| On nectar, sugar cells cut off from the brain | mouth stays in |
| Thirsty | walks to the water and drinks |
| Crumb dropped nearby | finds it and eats it |
| Tired (urge on, one run) | stands still and recovers |
| Shadow from left / right | turns away, only 8-20 degrees |
| Walking into grass | the blade bends over and springs back |
| A minute alone, urge on | eats, drinks, stays within 50 mm, never falls |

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

```powershell
& "$env:USERPROFILE\.flysim\env\Scripts\python.exe" tests\check_stage4.py
```

```powershell
& "$env:USERPROFILE\.flysim\env\Scripts\python.exe" tests\check_stage5.py
```

Stage 1 measures walking. Stage 2 compares the brain spike by spike with the original Brian2
model (recorded in `tests/data`) and re-runs the results above.
Stage 3 switches senses on and measures the body, with the wiring cut as a control.
Stages 4 and 5 play out the situations above. Each takes one to two minutes.

## Files

- `flysim/body.py`, `walker.py`, `fly.py`, `window.py`: body, walking controller, walking window
- `flysim/build_brain.py`: downloads and prepares the wiring, and marks the corrected cells
- `flysim/brain.py`: the brain simulation
- `flysim/probe.py`: named neuron groups and the experiments
- `flysim/brain_window.py`: the live brain window
- `flysim/link.py`: descending neurons to walking speed and turn
- `flysim/creature.py`: brain and body running together, and the urge to wander
- `flysim/world.py`: grass, flower, water, crumbs, shadow
- `flysim/senses.py`: the senses and the needs
- `flysim/flight.py`, `air.py`: starting, steering and ending a flight; forces in the air
- `flysim/live_window.py`: the main window
- `run.py`, `start.bat`: starting it
