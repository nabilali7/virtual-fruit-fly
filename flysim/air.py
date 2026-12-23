"""Wings: forces in the air, and holding balance. Runs compiled, next to the walking controller.

The wings beat about 200 times a second. Instead of every single beat, the physics gets the
average force of a beat, applied at the body's centre of mass. The fly is never moved or
turned directly: it rises, tilts and turns only because of these forces and torques.

HAND-MADE: the balance (real flies use their halteres and the nerve cord for it), the
strength limits, and the speeds asked for in flight.py.
"""
import numpy as np
from numba import njit

G = 9810.0                   # mm/s2
BEATS = 200.0                # wing beats per second, for drawing
MAX_LIFT = 2.0               # strongest wing force, in body weights (real flies: about 2)
NOSE_UP = 0.45               # rad, body angle while hovering
STIFF, DAMP = 70.0 ** 2, 1.6 * 70.0  # balance: how fast and how smoothly it levels
MAX_SPIN = 6000.0            # rad/s2, strongest turning effect of the wings
DRAG = 4.0                   # 1/s, air resistance
# Slots of the order array
WINGS, LEGS_POSE, SPEED, CLIMB, YAW = range(5)
WALK, TUCK, REACH, PUSH = range(4)  # what the legs do


@njit(nogil=True, cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(nogil=True, cache=True)
def wing_forces(order, mass, inertia, xmat, com, at, qvel, out):
    """Write force and torque for the thorax into `out` (6 numbers, world frame)."""
    if order[WINGS] <= 0:
        out[:] = 0
        return
    r = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            r[i, j] = xmat[3 * i + j]
    v = qvel[:3]
    spin = np.empty(3)
    for i in range(3):
        spin[i] = qvel[3 + i]
    yaw = np.arctan2(r[1, 0], r[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    ahead, aside = c * v[0] + s * v[1], -s * v[0] + c * v[1]
    # Wanted acceleration, limited so that it never has to lean over too far.
    a = min(max(12 * (order[SPEED] - ahead) + DRAG * ahead, -0.6 * G), 0.6 * G)
    b = min(max(-12 * aside + DRAG * aside + ahead * order[YAW], -0.6 * G), 0.6 * G)
    up = G + min(max(18 * (order[CLIMB] - v[2]) + DRAG * v[2], -0.7 * G), 0.9 * G)
    want = np.array([c * a - s * b, s * a + c * b, up])
    size = np.sqrt((want ** 2).sum())
    want /= size
    # The wing force points up when the nose is NOSE_UP: a fixed direction in the body.
    cn, sn = np.cos(NOSE_UP), np.sin(NOSE_UP)
    push = np.empty(3)
    for i in range(3):
        push[i] = sn * r[i, 0] + cn * r[i, 2]
    force = mass * min(size, MAX_LIFT * G)
    # Balance: torque that turns the push direction towards the wanted one, plus yaw rate.
    lean = _cross(push, want)
    torque = np.zeros(3)
    wanted_spin = np.array([0.0, 0.0, order[YAW]])
    for k in range(3):       # in the body frame, where the inertia is simple
        e = r[0, k] * lean[0] + r[1, k] * lean[1] + r[2, k] * lean[2]
        w = r[0, k] * wanted_spin[0] + r[1, k] * wanted_spin[1] + r[2, k] * wanted_spin[2]
        t = inertia[k] * min(max(STIFF * e + DAMP * (w - spin[k]), -MAX_SPIN), MAX_SPIN)
        for i in range(3):
            torque[i] += r[i, k] * t
    f = np.empty(3)
    for i in range(3):
        f[i] = force * push[i] * order[WINGS] - mass * DRAG * v[i]
    shift = _cross(com - at, f)
    for i in range(3):
        out[i], out[3 + i] = f[i], torque[i] * order[WINGS] + shift[i]
