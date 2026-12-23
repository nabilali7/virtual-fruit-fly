"""Download the wiring map (once) and convert it to a compact, fast-loading form.

Sources, pinned to exact versions and checked after download:
  wiring  github.com/philshiu/Drosophila_brain_model   (FlyWire map, version 783)
  names   github.com/flyconnectome/flywire_annotations
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
VERSION = "2"  # raise when the prepared files change, so old copies are rebuilt
RAW, READY = DATA / "raw", DATA / "brain"
MODEL = ("https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/"
         "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/")
NAMES = ("https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
         "a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/")
FILES = {
    "Connectivity_783.parquet": (MODEL + "Connectivity_783.parquet",
        "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"),
    "Completeness_783.csv": (MODEL + "Completeness_783.csv",
        "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311"),
    "figures.ipynb": (MODEL + "figures.ipynb",
        "33cd73c0b4b4a291c51b7bab639c4fa28978e49e111ff0d6adbca5687addb84c"),
    "annotations.tsv": (NAMES + "Supplemental_file1_neuron_annotations.tsv",
        "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"),
}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = RAW / name
        if not path.exists():
            print(f"Downloading {name} ...", flush=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            part.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise RuntimeError(f"{path} is damaged. Delete it and start again.")


def build():
    import pyarrow.parquet as pq
    download()
    print("Preparing the brain (once)...", flush=True)
    lines = (RAW / "Completeness_783.csv").read_text().splitlines()[1:]
    ids = np.array([int(l.split(",")[0]) for l in lines], np.int64)
    n = len(ids)
    table = pq.read_table(RAW / "Connectivity_783.parquet", columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    pre, post, weight = (table.column(i).to_numpy() for i in range(3))
    del table
    assert np.abs(weight).max() < 32768 and pre.max() < n and post.max() < n
    order = np.lexsort((post, pre))
    start = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(pre, minlength=n), out=start[1:])
    post, weight = post[order].astype(np.int32), weight[order].astype(np.int16)

    note = {}
    with open(RAW / "annotations.tsv", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            note[int(r["root_id"])] = r

    def column(name):
        return np.array([note.get(i, {}).get(name, "") for i in ids.tolist()])

    # Corrections to the smell centre's local neurons (class ALLN). See README.
    #   1 = lab measurement says calming, map's computer guess said exciting -> sign flipped
    #   2 = no lab evidence of exciting, guess very unsure -> treated as calming (assumption)
    #   3 = lab says exciting -> kept, at a quarter of the strength (hand-tuned)
    known, local = column("known_nt"), column("cell_class") == "ALLN"
    has_out = start[:-1] < start[1:]
    sign = np.zeros(n, int)
    sign[has_out] = np.sign(weight[start[:-1][has_out]])
    first = np.array([k.split(",")[0].split(";")[0].strip() for k in known])
    exciting = local & (sign > 0)
    reason = np.zeros(n, np.int8)
    reason[exciting] = 2
    reason[exciting & np.isin(first, ["gaba", "glutamate"])] = 1
    reason[exciting & np.char.startswith(known, "acetylcholine")] = 3
    # Position of each neuron in micrometres (map voxels are 4 x 4 x 40 nm).
    place = np.stack([[float(v or "nan") for v in column(f"pos_{a}")] for a in "xyz"], 1)
    place = (place * [0.004, 0.004, 0.04]).astype(np.float32)

    READY.mkdir(parents=True, exist_ok=True)
    for name, value in dict(
            ids=ids, start=start, post=post, weight=weight, type=column("cell_type"),
            other_type=column("hemibrain_type"), side=column("side"),
            super_class=column("super_class"), sub_class=column("cell_sub_class"),
            cell_class=column("cell_class"), reason=reason, place=place).items():
        np.save(READY / f"{name}.npy", value)

    # The authors' exact neuron lists. They were written for the older map version 630.
    book = json.loads((RAW / "figures.ipynb").read_text(encoding="utf8"))
    code = "\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
    lists = {}
    for name, body in re.findall(r"^(neu_\w+|three_inhibitory)\s*=\s*\[([^\]]*)\]", code, re.M):
        found = [int(x) for x in re.findall(r"\d{18}", body)]
        if found:
            lists[name] = found
    (READY / "notebook_lists.json").write_text(json.dumps(lists, indent=1))
    (READY / "done.txt").write_text(VERSION)


def ensure():
    done = READY / "done.txt"
    if not done.exists() or done.read_text() != VERSION:
        build()


if __name__ == "__main__":
    build()
