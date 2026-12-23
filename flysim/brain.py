"""The whole fly brain: about 138,600 leaky integrate-and-fire neurons.

Same equations, parameters and order of events as the reference model
(philshiu/Drosophila_brain_model, model.py), written for speed.
"""
from __future__ import annotations

import json

import numba as nb
import numpy as np

from . import build_brain

DT = 0.1                 # ms per step
T_MEMBRANE, T_SYNAPSE = 20.0, 5.0  # ms
THRESHOLD = 7.0          # mV above rest (-52 -> -45)
REFRACTORY = 22          # steps (2.2 ms)
DELAY = 18               # steps (1.8 ms)
W_SYN = 0.275            # mV per synapse
KICK = 250 * W_SYN       # mV per input event: enough to make a neuron fire
RING = REFRACTORY + 1
BLOCK = 256

_EM, _EG = np.float32(np.exp(-DT / T_MEMBRANE)), np.float32(np.exp(-DT / T_SYNAPSE))
_C = T_SYNAPSE / (T_MEMBRANE - T_SYNAPSE)
_GV = np.float32(_C * (np.exp(-DT / T_MEMBRANE) - np.exp(-DT / T_SYNAPSE)))


# These two loops do most of the work. They are written so the compiler can use vector
# instructions (whole-array slices, sums instead of max): about 8x faster than the obvious way.
@nb.njit(fastmath=True, cache=True, nogil=True, error_model="numpy")
def _decay(u, g):
    """Exact update of one block. Returns > 0 if any neuron is above threshold."""
    tiny, zero, threshold = np.float32(1e-20), np.float32(0), np.float32(THRESHOLD)
    over = zero
    for i in range(u.shape[0]):
        gi = g[i]
        ui = u[i] * _EM + gi * _GV
        gi = gi * _EG
        u[i] = ui if ui * ui > tiny else zero  # avoid slow denormal numbers
        g[i] = gi if gi * gi > tiny else zero
        d = ui - threshold
        over += d if d > zero else zero
    return over


@nb.njit(fastmath=True, cache=True, nogil=True, error_model="numpy")
def _energy(u, g):
    total = np.float32(0)
    for i in range(u.shape[0]):
        total += u[i] * u[i] + g[i] * g[i]
    return total


@nb.njit(cache=True, nogil=True)
def _run(steps, clock, u, g, awake, ring, ring_n, no_rest, start, post, weight, gain,
         inputs, chance, rng, counts, kick_step, kick_neuron):
    """Advance `steps` steps. Adds spikes to `counts`. Returns the total spike count."""
    n = len(u)
    blocks = (n + BLOCK - 1) // BLOCK
    w_syn, zero = np.float32(W_SYN), np.float32(0)
    total, k = 0, 0
    s0, s1 = rng[0], rng[1]
    for step in range(clock, clock + steps):
        # 1. Update everyone (silent blocks are skipped).
        slot_now = step % RING
        fired = 0
        hot = 0
        for b in range(blocks):
            if not awake[b]:
                continue
            a, e = b * BLOCK, min(n, (b + 1) * BLOCK)
            over = _decay(u[a:e], g[a:e])
            if step % 64 == 0 and _energy(u[a:e], g[a:e]) < 1e-8:
                u[a:e] = zero
                g[a:e] = zero
                awake[b] = 0
            if over > zero:
                awake[b] = 2
                hot += 1
        # 2. Who crosses the threshold?
        if hot:
            for b in range(blocks):
                if awake[b] == 2:
                    awake[b] = 1
                    for i in range(b * BLOCK, min(n, (b + 1) * BLOCK)):
                        if u[i] > THRESHOLD:
                            ring[slot_now, fired] = i
                            fired += 1
                            counts[i] += 1
        ring_n[slot_now] = fired
        total += fired
        # 3. Spikes from 1.8 ms ago arrive.
        slot = (step - DELAY) % RING
        for j in range(ring_n[slot]):
            i = ring[slot, j]
            strength = w_syn * gain[i]
            if strength == zero:
                continue
            for q in range(start[i], start[i + 1]):
                t = post[q]
                g[t] += strength * weight[q]
                awake[t // BLOCK] |= 1
        # 4. Neurons that fired in the last 2.2 ms are resting: input to them is lost.
        #    (Brian2's "unless refractory" does this too; it matters a lot.)
        for back in range(1, REFRACTORY):
            slot = (step - back) % RING
            for j in range(ring_n[slot]):
                i = ring[slot, j]
                if not no_rest[i]:
                    u[i], g[i] = zero, zero
        # 5. Outside input: random kicks at the requested rates, plus any scripted ones.
        for j in range(len(inputs)):
            s0, s1 = s1, s0  # xorshift128+
            s1 ^= s1 << np.uint64(23)
            s1 ^= (s1 >> np.uint64(17)) ^ s0 ^ (s0 >> np.uint64(26))
            if np.float64((s0 + s1) >> np.uint64(11)) * 1.1102230246251565e-16 < chance[j]:
                u[inputs[j]] += np.float32(KICK)
                awake[inputs[j] // BLOCK] |= 1
        while k < len(kick_step) and kick_step[k] == step:
            u[kick_neuron[k]] += np.float32(KICK)
            awake[kick_neuron[k] // BLOCK] |= 1
            k += 1
        # 6. Reset the neurons that fired.
        for j in range(fired):
            i = ring[slot_now, j]
            u[i], g[i] = zero, zero
    rng[0], rng[1] = s0, s1
    return total


class Brain:
    def __init__(self, seed: int = 1, corrected: bool = True):
        """corrected=False gives the wiring exactly as published (it can run away)."""
        build_brain.ensure()

        def load(name):  # memory-mapped: read from disk on demand, shared between processes
            return np.asarray(np.load(build_brain.READY / f"{name}.npy", mmap_mode="r"))

        self.ids = load("ids")
        self.start, self.post, self.weight = load("start"), load("post"), load("weight")
        self.type, self.other_type, self.side = load("type"), load("other_type"), load("side")
        self.sub_class, self.cell_class = load("sub_class"), load("cell_class")
        self.super_class = load("super_class")
        self.n = len(self.ids)
        self.notebook = json.loads((build_brain.READY / "notebook_lists.json").read_text())
        self.index = {int(x): i for i, x in enumerate(self.ids)}
        self.reason, self.place = load("reason"), load("place")
        self.use(corrected)
        self.reset(seed)

    def use(self, corrected: bool):
        """Choose corrected or as-published wiring. `gain` scales each neuron's output."""
        self.corrected = corrected
        self.gain = np.ones(self.n, np.float32)
        if corrected:
            self.gain[(self.reason == 1) | (self.reason == 2)] = -1
            self.gain[self.reason == 3] = 0.25

    def reset(self, seed: int = 1):
        n = self.n
        self.clock = RING
        self.u, self.g = np.zeros(n, np.float32), np.zeros(n, np.float32)
        self.awake = np.zeros((n + BLOCK - 1) // BLOCK, np.uint8)
        self.ring, self.ring_n = np.zeros((RING, n), np.int32), np.zeros(RING, np.int64)
        r = np.random.default_rng(seed)
        self.rng = r.integers(1, 2**63, 2, dtype=np.uint64)
        self.set_inputs([])

    def set_inputs(self, groups):
        """groups: list of (neuron indices, rate in Hz). Replaces the previous inputs."""
        self.no_rest = np.zeros(self.n, bool)  # as in the reference: driven cells don't rest
        idx = [np.asarray(i, np.int64) for i, _ in groups]
        self.inputs = np.concatenate(idx) if idx else np.zeros(0, np.int64)
        self.chance = (np.concatenate([np.full(len(i), hz * DT / 1000)
                                       for i, (_, hz) in zip(idx, groups)])
                       if idx else np.zeros(0))
        self.no_rest[self.inputs] = True

    def run(self, ms: float, kicks=None) -> np.ndarray:
        """Advance the brain; returns how many times each neuron fired."""
        steps = round(ms / DT)
        counts = np.zeros(self.n, np.int32)
        ks, kn = kicks if kicks is not None else (np.zeros(0, np.int64),) * 2
        self.total = _run(steps, self.clock, self.u, self.g, self.awake, self.ring, self.ring_n,
                          self.no_rest, self.start, self.post, self.weight, self.gain,
                          self.inputs, self.chance, self.rng, counts, ks, kn)
        self.clock += steps
        return counts

    # ---- finding neurons
    def find(self, cell_type: str, side: str | None = None) -> np.ndarray:
        """Neurons whose primary type name matches exactly, on one or both sides."""
        hit = self.type == cell_type
        if side:
            hit &= self.side == side
        return np.flatnonzero(hit)

    def from_ids(self, ids) -> np.ndarray:
        return np.array([self.index[i] for i in ids if i in self.index], np.int64)
