"""
BRACS whole-slide images: labels, official split and UNI2-h bags (TRIDENT), shared by train_abmil_bracs.py
(supervised baseline) and eval_slide_zeroshot.py (zero-shot).

Labels and split come from the official WSI folder layout
    BRACS_WSI/<train|val|test>/Group_<BT|AT|MT>/Type_<N|PB|UDH|FEA|ADH|DCIS|IC>/BRACS_<id>.svs
or from a CSV with columns slide_id,label,split (label = 7-class subtype code), e.g. the labels.csv written by
train_abmil_bracs.py. Official split: 395 train / 65 val / 87 test slides.
    7 classes: N PB UDH FEA ADH DCIS IC
    3 classes: benign (N PB UDH) / atypical (FEA ADH) / malignant (DCIS IC)

    from bracs_wsi import BracsWSI
    ds = BracsWSI(features_dir, labels="labels.csv", split="test")     # or wsi_root=".../BRACS_WSI"
    ds.load()                                                         # optional: cache all bags in RAM (fp16)
    for slide_id, patches in ds:                                      # patches [N, 1536] fp16 tensor
        ...
"""
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

SUBTYPES = ["N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC"]
GROUPS = {"N": "benign", "PB": "benign", "UDH": "benign",
          "FEA": "atypical", "ADH": "atypical",
          "DCIS": "malignant", "IC": "malignant"}
GROUP_NAMES = ["benign", "atypical", "malignant"]
SPLITS = {"train": "train", "training": "train", "val": "val", "validation": "val",
          "test": "test", "testing": "test"}


# ----------------------------------------------------------------------------- labels
def index_bracs_wsi(root):
    """Official BRACS WSI layout -> rows {slide_id, label (subtype), split}. The subtype comes from the
    parent folder (Type_ADH -> ADH), the split from the nearest train/val/test ancestor."""
    root = Path(root)
    rows, bad = [], []
    for p in sorted(root.rglob("*.svs")):
        parts = [q.lower() for q in p.relative_to(root).parts[:-1]]
        if any("previous" in q for q in parts):
            continue
        sub = p.parent.name.split("_")[-1].upper()
        split = next((SPLITS[q] for q in reversed(parts) if q in SPLITS), None)
        if sub not in GROUPS or split is None:
            bad.append(str(p.relative_to(root)))
            continue
        rows.append({"slide_id": p.stem, "label": sub, "split": split})
    if bad:
        print(f"[bracs] skipped {len(bad)} slides with no recognised subtype/split, e.g. {bad[:3]}")
    return rows


def read_labels(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = r["label"].strip().upper()
        r["split"] = SPLITS[r["split"].strip().lower()]
        if r["label"] not in GROUPS:
            raise ValueError(f"unknown subtype {r['label']!r} for {r['slide_id']} in {path}")
    return rows


def write_labels(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["slide_id", "label", "split"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_label_rows(labels=None, wsi_root=None):
    if (labels is None) == (wsi_root is None):
        raise ValueError("give exactly one of labels (CSV) or wsi_root (BRACS_WSI folder)")
    return read_labels(labels) if labels else index_bracs_wsi(wsi_root)


# ----------------------------------------------------------------------------- features
def feature_files(features_dir):
    """slide_id -> extension; fp16 .npy (stage_bags.py) preferred over TRIDENT .h5."""
    files = os.listdir(features_dir)
    ext = {f[:-4]: ".npy" for f in files if f.endswith(".npy") and not f.endswith(".part.npy")}
    for f in files:
        if f.endswith(".h5"):
            ext.setdefault(f[:-3], ".h5")
    return ext


def read_bag(features_dir, slide_id, ext):
    path = os.path.join(features_dir, slide_id + ext)
    if ext == ".npy":
        x = np.load(path)
    else:
        import h5py
        with h5py.File(path, "r") as f:
            x = f["features"][:]
    if x.ndim == 3:            # some TRIDENT versions store [1, N, D]
        x = x[0]
    return torch.from_numpy(np.ascontiguousarray(x)).half()


class BracsWSI:
    """Labelled BRACS slides of one split that have a feature file. Iterating yields (slide_id, patches fp16)."""

    def __init__(self, features_dir, labels=None, wsi_root=None, split="test", verbose=True):
        rows = load_label_rows(labels, wsi_root)
        self.all_rows = rows
        if split != "all":
            rows = [r for r in rows if r["split"] == split]
        self.ext = feature_files(features_dir)
        self.missing = [r["slide_id"] for r in rows if r["slide_id"] not in self.ext]
        rows = [r for r in rows if r["slide_id"] in self.ext]
        self.features_dir, self.split, self.rows = features_dir, split, rows
        self.slide_ids = [r["slide_id"] for r in rows]
        self.subtypes = [r["label"] for r in rows]
        self.cache = {}
        if verbose:
            counts = "  ".join(f"{c}:{self.subtypes.count(c)}" for c in SUBTYPES)
            print(f"[bracs] split {split}: {len(rows)} slides with features ({counts})"
                  + (f"; {len(self.missing)} without features: {self.missing[:5]}" if self.missing else ""), flush=True)

    def __len__(self):
        return len(self.rows)

    def labels(self, task):
        """Class names per slide for task '7class' (subtype codes) or '3class' (benign/atypical/malignant)."""
        return list(self.subtypes) if task == "7class" else [GROUPS[s] for s in self.subtypes]

    def get(self, slide_id):
        if slide_id in self.cache:
            return self.cache[slide_id]
        return read_bag(self.features_dir, slide_id, self.ext[slide_id])

    def load(self, verbose=True):
        """Cache every bag in RAM (fp16): the evaluation can then run every epoch without touching the disk."""
        t0, nbytes = time.time(), 0
        for i, s in enumerate(self.slide_ids):
            if s not in self.cache:
                self.cache[s] = read_bag(self.features_dir, s, self.ext[s])
            nbytes += self.cache[s].numel() * 2
        if verbose:
            print(f"[bracs] cached {len(self.cache)} bags, {nbytes / 1e9:.1f} GB ({time.time() - t0:.0f} s)", flush=True)
        return self

    def __iter__(self):
        for s in self.slide_ids:
            yield s, self.get(s)
