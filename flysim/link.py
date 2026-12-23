"""The link from brain to legs: descending neurons in, walking speed and turn out.

In a real fly these neurons run down into the nerve cord, which works the legs. The nerve
cord is not in the brain map, so the few numbers below stand in for it. They are hand-set
and are the same all the time: nothing here looks at which stimulus is on.
"""
from __future__ import annotations

import numpy as np

JUMP_HZ = 50.0  # firing that means "jump"
LAND_HZ = 25.0  # firing that means "touch down"
SMOOTH_MS = 100.0  # the legs follow the average firing over about this long
# mm/s of walking per Hz of firing (average of the left and right cell)
FORWARD = {"DNp09": 0.12, "DNg100": 0.18}
BACKWARD = {"MDN": 0.5}
# turn command (1 = sharpest) per Hz of left-minus-right difference
TURN = {"DNa02": 1 / 150, "DNa01": 1 / 300}
MOUTH = "CB0701"  # MN9, the motor neuron that extends the mouth
MOUTH_HZ = (5.0, 15.0)  # mouth starts to come out / is fully out
# In the air. Steering: left minus right, like TURN.
AIR_TURN = {"DNb01": 1 / 140, "DNa04": 1 / 140, "DNa15": 1 / 140}
ESCAPE, TAKE_OFF, LAND = "DNp01", "DNp11", ("DNp07", "DNp10")
# Shown in the panel only: the body cannot do these yet.
WISHES = {"DNg62": "groom", "DNge078": "groom"}
CELLS = (*FORWARD, *BACKWARD, *TURN, MOUTH, *WISHES, *AIR_TURN, ESCAPE, TAKE_OFF, *LAND)


class Link:
    def __init__(self, brain):
        self.cells = {c: [brain.find(c, s) for s in ("left", "right")] for c in CELLS}
        self.reset()

    def reset(self):
        self.hz = {c: np.zeros(2) for c in CELLS}
        self.speed = self.turn = self.mouth = self.air_turn = 0.0

    def update(self, spikes: np.ndarray, ms: float):
        """Take the spike counts of the last `ms` and set `speed` (mm/s) and `turn`."""
        mix = 1 - np.exp(-ms / SMOOTH_MS)
        for c, sides in self.cells.items():
            now = np.array([spikes[i].mean() if len(i) else 0.0 for i in sides]) * 1000 / ms
            self.hz[c] += (now - self.hz[c]) * mix
        hz = self.hz
        self.speed = float(sum(k * hz[c].mean() for c, k in FORWARD.items())
                           - sum(k * hz[c].mean() for c, k in BACKWARD.items()))
        self.turn = float(np.clip(sum(k * (hz[c][0] - hz[c][1]) for c, k in TURN.items()), -1, 1))
        self.air_turn = float(np.clip(sum(k * (hz[c][0] - hz[c][1]) for c, k in AIR_TURN.items()), -1, 1))
        # Both sides must fire. Taste does that; a target on the right fires only the left one.
        low, high = MOUTH_HZ
        self.mouth = float(np.clip((hz[MOUTH].min() - low) / (high - low), 0, 1))
        # Hand-made rule: the legs hold still while the mouth is out. Real flies stop to
        # feed too, but the wiring alone does not do it here.
        self.speed *= 1 - self.mouth
        self.turn *= 1 - self.mouth
        return self.speed, self.turn

    def jump(self) -> str:
        """Do the neurons that make a fly take off fire hard enough? Says which kind."""
        if self.hz[ESCAPE].mean() > JUMP_HZ:
            return "escape"
        # One DNp11 alone also fires for things seen on one side; a take-off needs both.
        return "urge" if self.hz[TAKE_OFF].min() > JUMP_HZ else ""

    def land(self) -> bool:
        return bool(np.mean([self.hz[c].mean() for c in LAND]) > LAND_HZ)

    def wishes(self) -> list[str]:
        return sorted({w for c, w in WISHES.items() if self.hz[c].max() > 8})
