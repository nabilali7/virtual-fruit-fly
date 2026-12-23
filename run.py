"""Start the virtual fly. `python run.py --help` lists the options."""
import argparse
import os

# On laptops with two graphics chips, ask Windows for the NVIDIA one.
# Must be set before any graphics library loads.
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")


def main():
    p = argparse.ArgumentParser(description="Virtual fruit fly")
    p.add_argument("--selftest", type=float, metavar="SECONDS",
                   help="open the window for a while, save screenshots, print frame rate")
    a = p.parse_args()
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
