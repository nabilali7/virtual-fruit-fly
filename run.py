"""Start the virtual fly. `python run.py --help` lists the options."""
import argparse
import os

# On laptops with two graphics chips, ask Windows for the NVIDIA one.
# Must be set before any graphics library loads.
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")


def full_speed():
    """Ask Windows not to slow this program down to save power. Only affects this program."""
    if os.name != "nt":
        return
    import ctypes
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong
    state = (ctypes.c_ulong * 3)(1, 1, 0)  # version, "execution speed" throttling, off
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state), 12)


def fly(selftest):
    print("Loading brain and body (the first time it downloads about 136 MB)...", flush=True)
    from flysim.creature import Creature
    from flysim.live_window import LiveWindow
    c = Creature(world=True)
    c.wander = True
    c.step()  # compile before the window opens
    c.reset()
    window = LiveWindow(c)
    if not selftest:
        print("Window open. F drops food, X casts a shadow, T takes off, H shows all keys. Close it or press Esc to quit.")
        window.run()
        return
    from pathlib import Path
    out = Path("output")
    out.mkdir(exist_ok=True)
    log, memory = window.run(selftest, {selftest * f: out / f"live{i}.png" for i, f in enumerate((.12, .3, .6, .9))})
    print("  ".join(f"{f:.0f},{x:.2f}" for f, x in log))
    print(f"memory: {memory:.0f} MB")


def brain(selftest):
    print("Loading the brain (the first time it downloads about 136 MB)...", flush=True)
    from flysim.brain import Brain
    from flysim.brain_window import BrainWindow
    b = Brain()
    b.run(1)  # compile before the window opens
    window = BrainWindow(b)
    if not selftest:
        print("Window open. Press 1-8 to stimulate. Close it or press Esc to quit.")
        window.run()
        return
    import glfw
    from pathlib import Path
    out = Path("output")
    out.mkdir(exist_ok=True)
    # target on the left, then looming, then smell, then smell in the uncorrected wiring
    keys = {1: glfw.KEY_S, 1.1: glfw.KEY_1, 4: glfw.KEY_0, 4.1: glfw.KEY_4, 7: glfw.KEY_0,
            7.1: glfw.KEY_8, 10: glfw.KEY_O, 13: glfw.KEY_0}
    log, memory = window.run(selftest, {3.5: out / "brain_target.png", 9.5: out / "brain_smell.png",
                                        12.5: out / "brain_runaway.png"}, keys)
    for line in log:
        print(*line)
    print(f"drawn by {window.gpu}, memory {memory:.0f} MB")


def main():
    p = argparse.ArgumentParser(description="Virtual fruit fly")
    p.add_argument("--selftest", type=float, metavar="SECONDS",
                   help="open the window for a while, save screenshots, print frame rate")
    p.add_argument("what", nargs="?", choices=("fly", "body", "brain"), default="fly",
                   help="fly: brain and body together. body or brain: only that part")
    a = p.parse_args()
    full_speed()
    if a.what == "brain":
        return brain(a.selftest)
    if a.what == "fly":
        return fly(a.selftest)
    print("Loading the fly (a few seconds)...", flush=True)
    from flysim.fly import Fly
    from flysim.window import Window
    window = Window(Fly())
    if not a.selftest:
        print("Window open. Close it or press Esc to quit.")
        window.run()
        return
    from pathlib import Path
    out = Path("output")
    out.mkdir(exist_ok=True)
    log, memory = window.run(a.selftest, {1.5: out / "standing.png", 6.5: out / "walking.png",
                                          a.selftest - 0.5: out / "late.png"})
    print("second-by-second (frames/s, x real time):")
    print("  ".join(f"{f:.0f},{x:.2f}" for f, x in log))
    print(f"memory: {memory:.0f} MB")


if __name__ == "__main__":
    main()
