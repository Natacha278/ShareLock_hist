"""
CAMELYON16 whole-slide images (sentinel lymph nodes, breast cancer metastases): labels, lesion stage and UNI2-h bags,
for eval_slide_zeroshot.py (zero-shot) and the trainers that monitor it.

Labels come from an annotation CSV with one row per slide, e.g. /scratch/natgill/camelyon16/CAMELYON16.csv:
    required  WSI (or slide_id / case_id), GT (Normal / Tumor)
    optional  lesion_stage (macro / micro / ITC), tumor_area_pct, max_lesion_diam_mm, n_lesions, split (train / test)
Split: the 'split' column if there is one, else the slide name (normal_* / tumor_* = official training set,
test_* = official test set). The full set is 399 slides: 270 training (159 normal, 111 tumor) + 129 test (80 / 49).
The lesion stage of that CSV comes from the largest lesion's diameter (ITC < 0.2 mm <= micro <= 2 mm < macro); it
does not match the official reference.csv Macro / Micro labels of the test set exactly.

Tasks (binary; classes normal / tumor, class 1 = tumor so the binary ROC AUC scores p(tumor)):
    tumor   every slide
    macro   normal slides + tumor slides whose largest lesion is a macrometastasis
    micro   normal slides + tumor slides whose largest lesion is a micrometastasis
    itc     normal slides + tumor slides with isolated tumour cells only
A tumor slide without a stage enters 'tumor' only.

    from camelyon16_wsi import Camelyon16WSI
    ds = Camelyon16WSI(features_dir, labels="CAMELYON16.csv", split="all").load()   # load(): fp16 bags in RAM
    for slide_id, patches in ds:                                                    # patches [N, 1536] fp16
        ...
"""
import csv
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bracs_wsi import feature_files, read_bag

CLASS_NAMES = ["normal", "tumor"]
STAGES = ["macro", "micro", "itc"]
TASKS = ("tumor", "macro", "micro", "itc")
SPLITS = {"train": "train", "training": "train", "test": "test", "testing": "test"}
_GT = {"normal": "normal", "negative": "normal", "0": "normal",
       "tumor": "tumor", "tumour": "tumor", "positive": "tumor", "1": "tumor"}
_STAGE = {"macro": "macro", "macrometastasis": "macro", "micro": "micro", "micrometastasis": "micro",
          "itc": "itc", "": ""}


def norm_id(s):
    """'Test_001.tif' / ' test_001 ' -> 'test_001' (slide ids are matched case-insensitively)."""
    s = str(s).strip()
    for ext in (".tif", ".tiff", ".svs", ".npy", ".h5"):
        if s.lower().endswith(ext):
            s = s[:-len(ext)]
    return s.lower()


def split_of_name(slide_id):
    s = slide_id.lower()
    if s.startswith("test"):
        return "test"
    if s.startswith(("normal", "tumor")):
        return "train"
    return None


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


# ----------------------------------------------------------------------------- labels
def read_labels(path):
    """Annotation CSV -> rows {slide_id, label (normal|tumor), split (train|test), stage (macro|micro|itc|''),
    tumor_area_pct, max_lesion_diam_mm, n_lesions}."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}
        id_col = next((cols[c] for c in ("wsi", "slide_id", "case_id", "slide") if c in cols), None)
        gt_col = next((cols[c] for c in ("gt", "label") if c in cols), None)
        if id_col is None or gt_col is None:
            raise ValueError(f"{path}: needs a slide column (WSI / slide_id / case_id) and a label column (GT / label); "
                             f"has {reader.fieldnames}")
        rows, seen, warn = [], set(), []
        for r in reader:
            if not (r.get(id_col) or "").strip():
                continue
            sid = norm_id(r[id_col])
            if sid in seen:
                raise ValueError(f"{path}: slide {sid} appears twice")
            seen.add(sid)
            label = _GT.get(str(r[gt_col]).strip().lower())
            if label is None:
                raise ValueError(f"{path}: unknown label {r[gt_col]!r} for {sid} (expected Normal / Tumor)")
            split = SPLITS.get(str(r.get(cols["split"], "")).strip().lower()) if "split" in cols else None
            split = split or split_of_name(sid)
            stage_raw = str(r.get(cols["lesion_stage"], "") or "").strip().lower() if "lesion_stage" in cols else ""
            stage = _STAGE.get(stage_raw)
            if stage is None:
                raise ValueError(f"{path}: unknown lesion_stage {stage_raw!r} for {sid} (expected macro / micro / ITC)")
            if label == "normal" and stage:
                warn.append(f"{sid}: normal slide with lesion stage {stage!r} (stage ignored)")
                stage = ""
            rows.append({"slide_id": sid, "label": label, "split": split, "stage": stage,
                         "tumor_area_pct": _float(r.get(cols.get("tumor_area_pct", ""), None)),
                         "max_lesion_diam_mm": _float(r.get(cols.get("max_lesion_diam_mm", ""), None)),
                         "n_lesions": _float(r.get(cols.get("n_lesions", ""), None))})
    no_split = [r["slide_id"] for r in rows if r["split"] is None]
    if no_split:
        warn.append(f"{len(no_split)} slides with no split (no 'split' column, name not normal_/tumor_/test_): "
                    f"{no_split[:3]}; they are kept for --c16-split all only")
    no_stage = [r["slide_id"] for r in rows if r["label"] == "tumor" and not r["stage"]]
    if no_stage and "lesion_stage" in cols:
        warn.append(f"{len(no_stage)} tumor slides without lesion_stage (task 'tumor' only): {no_stage[:3]}")
    for w in warn:
        print(f"[c16] warning: {w}", flush=True)
    return rows


def read_slide_list(path):
    """Slide ids from a text file (one per line) or a CSV with a slide_id / WSI / case_id column."""
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    if not lines:
        return set()
    head = [c.strip().lower() for c in lines[0].split(",")]
    col = next((head.index(c) for c in ("slide_id", "wsi", "case_id", "slide") if c in head), None)
    if col is not None:
        return {norm_id(l.split(",")[col]) for l in lines[1:] if l.split(",")[col].strip()}
    return {norm_id(l.split(",")[0]) for l in lines}


# ----------------------------------------------------------------------------- dataset
class Camelyon16WSI:
    """Labelled CAMELYON16 slides of one split that have a feature file. Iterating yields (slide_id, patches fp16)."""

    def __init__(self, features_dir, labels, split="all", slide_list=None, verbose=True):
        rows = read_labels(labels)
        self.all_rows = rows
        if split != "all":
            rows = [r for r in rows if r["split"] == split]
        self.unknown_listed = []
        if slide_list:
            keep = read_slide_list(slide_list)
            self.unknown_listed = sorted(keep - {r["slide_id"] for r in rows})
            rows = [r for r in rows if r["slide_id"] in keep]
            if self.unknown_listed and verbose:
                print(f"[c16] {len(self.unknown_listed)} slides of {slide_list} are not in split {split} of {labels}: "
                      f"{self.unknown_listed[:5]}", flush=True)
        ext = feature_files(features_dir)
        stem = {s.lower(): s for s in ext}                       # file names keep their case
        self.missing = [r["slide_id"] for r in rows if r["slide_id"] not in stem]
        rows = [r for r in rows if r["slide_id"] in stem]
        self.features_dir, self.split, self.rows = features_dir, split, rows
        self.files = {r["slide_id"]: (stem[r["slide_id"]], ext[stem[r["slide_id"]]]) for r in rows}
        self.slide_ids = [r["slide_id"] for r in rows]
        self.meta = {r["slide_id"]: r for r in rows}
        self.cache = {}
        if verbose:
            print(f"[c16] split {split}: {len(rows)} slides with features ({self.describe()})"
                  + (f"; {len(self.missing)} without features: {self.missing[:5]}" if self.missing else ""), flush=True)

    def describe(self, ids=None):
        rows = [self.meta[s] for s in ids] if ids is not None else self.rows
        lab = [r["label"] for r in rows]
        st = [r["stage"] for r in rows if r["label"] == "tumor"]
        parts = [f"normal {lab.count('normal')}", f"tumor {lab.count('tumor')}: " +
                 ", ".join(f"{s} {st.count(s)}" for s in STAGES)]
        if st.count(""):
            parts[-1] += f", no stage {st.count('')}"
        splits = sorted({r["split"] or "?" for r in rows})
        if len(splits) > 1:
            parts.append(" / ".join(f"{s} {sum(1 for r in rows if (r['split'] or '?') == s)}" for s in splits))
        return "; ".join(parts)

    def __len__(self):
        return len(self.rows)

    def labels(self, task="tumor"):
        """Class name ('normal' | 'tumor') of every slide (the label does not depend on the task)."""
        return [r["label"] for r in self.rows]

    def in_task(self, slide_id, task):
        """Does the slide enter `task`? 'tumor': every slide; 'macro' / 'micro' / 'itc': normal slides and the tumor
        slides of that stage."""
        r = self.meta[slide_id]
        return task == "tumor" or r["label"] == "normal" or r["stage"] == task

    def task_counts(self, task, ids=None):
        ids = self.slide_ids if ids is None else ids
        lab = [self.meta[s]["label"] for s in ids if self.in_task(s, task)]
        return lab.count("normal"), lab.count("tumor")

    def _read(self, slide_id):
        stem, ext = self.files[slide_id]
        return read_bag(self.features_dir, stem, ext)

    def get(self, slide_id):
        if slide_id in self.cache:
            return self.cache[slide_id]
        return self._read(slide_id)

    def load(self, workers=8, verbose=True):
        """Cache every bag in RAM (fp16, read with `workers` threads): the evaluation can then run every epoch without
        touching the disk. The full 399 slides take ~20 GB with UNI2-h at 20x / 256 px."""
        t0 = time.time()
        todo = [s for s in self.slide_ids if s not in self.cache]
        with ThreadPoolExecutor(max(1, workers)) as ex:
            for s, x in zip(todo, ex.map(self._read, todo)):
                self.cache[s] = x
        nbytes = sum(self.cache[s].numel() * self.cache[s].element_size() for s in self.slide_ids)
        npat = sum(len(self.cache[s]) for s in self.slide_ids)
        if verbose:
            print(f"[c16] cached {len(self.slide_ids)} bags, {npat:,} patches, {nbytes / 1e9:.1f} GB "
                  f"({time.time() - t0:.0f} s)", flush=True)
        return self

    def __iter__(self):
        for s in self.slide_ids:
            yield s, self.get(s)
