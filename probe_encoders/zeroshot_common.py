#!/usr/bin/env python
"""
Shared zero-shot / retrieval evaluation for off-the-shelf pathology VLMs (used by eval_conch.py and
eval_conchz.py). Everything that defines the benchmark lives here, so both models are evaluated
identically and the numbers are comparable with summary_eval.csv:
  * dataset indexing ............ feat_precompute/extract_uni2h_test_data.py  (INDEXERS)
  * class names / templates ..... utils/zeroshot_prompts.py                   (CLASSES, TEMPLATES)
  * splits ...................... every split is embedded; MHIST (train/test) and BRACS
                                  (train/val/test) are scored per split and pooled ("all"); the
                                  official test split is the headline, as in summary_eval.csv
  * BreakHis .................... only --breakhis-mag images (default 40X) are embedded and scored
  * ARCH reading / caption dedup  linear_solution/extract_arch_features.py    (read_arch)
  * metrics ..................... balanced accuracy (+ BreakHis by magnification, bootstrap std),
                                  Recall@k both ways for ARCH

A model script only defines an adapter class with
  name, default                   short name (file prefix / summary column) and default weights
  __init__(path, device)          loads the model, sets self.eval_transform
  image_features(x) -> [B, D]     pooled image feature before the contrastive projection
  project(f)        -> [B, E]     projection + L2 norm (shared image-text space)
  text(list[str])   -> [T, E]     L2-normalised text embeddings
and calls zeroshot_common.main(Adapter).

Preprocessing ("standard" setting): shorter side resized to the model's input size keeping the
aspect ratio, bicubic, then a centre crop; normalisation taken from the model's own eval transform.
The script prints how far this is from that transform on a real image, so you can check they agree.

Two stages, both done by default:
  1. extract  -> <out-dir>/<dataset>/<name>_resizecrop.pt and metadata.csv
                 (raw pooled features + projected embeddings); cached, so re-running with other
                 prompts only re-encodes text. If the image selection changes, rows already in the
                 cache are reused and only missing images are embedded. Same for ARCH.
  2. evaluate -> <out-dir>/<run>/results.json, confusion_*.csv, prompts.json,
                 and one row appended to <out-dir>/summary_zeroshot.csv (column "model")
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO = Path(__file__).resolve().parents[1]
for sub in ("utils", "feat_precompute", "linear_solution"):
    sys.path.insert(0, str(REPO / sub))

from extract_uni2h_test_data import INDEXERS          # noqa: E402
from extract_arch_features import read_arch           # noqa: E402
from zeroshot_prompts import CLASSES, TEMPLATES       # noqa: E402

Image.MAX_IMAGE_PIXELS = None
MODE = "resizecrop"

# task -> (feature folder, label column in metadata.csv)   (same as utils/train_projection.py)
TASKS = {
    "bach": ("bach", "label"),
    "crc": ("crc", "label"),
    "mhist": ("mhist", "label"),
    "breakhis": ("breakhis", "label"),                  # benign vs malignant
    "breakhis_subtype": ("breakhis", "subtype"),        # 8 tumour subtypes
    "bracs": ("bracs", "label"),                        # 7 subtypes
    "bracs_3class": ("bracs", "group"),                 # benign / atypical / malignant
}
SPLIT_DATASETS = {"mhist", "bracs"}     # official splits: scored per split; test = headline (977 / 570)
SPLIT_ORDER = ("train", "val", "test")
ORGAN = {"bach": "breast", "breakhis": "breast", "breakhis_subtype": "breast", "bracs": "breast",
         "bracs_3class": "breast", "crc": "colorectal", "mhist": "colorectal"}
NATIVE_224 = {"crc", "mhist"}   # 224x224 images: keyed "<task>/native" like summary_eval.csv


def key(task):
    return f"{task}/{'native' if task in NATIVE_224 else MODE}"


# standard-protocol mean, as zs_mean_std_bal_acc in train_projection.py
STD_MEAN = ["bach", "crc", "mhist", "breakhis", "breakhis_subtype", "bracs", "bracs_3class"]


# ----------------------------------------------------------------------------- preprocessing
def resizecrop_transform(model):
    """Resize shorter side -> S (aspect kept), centre crop S x S, normalise as the model's eval transform."""
    probe = model.eval_transform(Image.new("RGB", (640, 480), (200, 150, 200)))
    size = int(probe.shape[-1])
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    for t in getattr(model.eval_transform, "transforms", []):
        if isinstance(t, transforms.Normalize):
            mean, std = tuple(map(float, t.mean)), tuple(map(float, t.std))
    bicubic = transforms.InterpolationMode.BICUBIC
    tf = transforms.Compose([transforms.Resize(size, interpolation=bicubic, antialias=True),
                             transforms.CenterCrop(size), transforms.ToTensor(),
                             transforms.Normalize(mean, std)])
    return tf, size, mean, std


def resize_transform(size, mean, std):
    """Whole image squashed to S x S (what extract_arch_features.py does for UNI2-h)."""
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(), transforms.Normalize(mean, std)])


def check_transform(model, tf, path):
    """Compare our resize-crop with model.eval_transform on one real (non-square) image."""
    img = Image.open(path).convert("RGB")
    a, b = tf(img), model.eval_transform(img)
    if a.shape != b.shape:
        print(f"  [transform check] shapes differ: ours {tuple(a.shape)} vs eval_transform {tuple(b.shape)}")
        return
    print(f"  [transform check] {Path(path).name} {img.size}: max |ours - eval_transform| = "
          f"{(a - b).abs().max():.4f}, mean {(a - b).abs().mean():.5f}  "
          f"(~0 means the model's eval transform is the same resize-crop)")


# ----------------------------------------------------------------------------- encoding
class Images(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = list(paths), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), i


@torch.inference_mode()
def encode_images(model, paths, tf, device, batch_size, workers):
    """-> raw pooled features [N,D], projected L2-normalised embeddings [N,E]."""
    amp = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    dl = DataLoader(Images(paths, tf), batch_size=batch_size, num_workers=workers,
                    pin_memory=device == "cuda")
    raw, emb = None, None
    t0 = time.time()
    for b, (x, idx) in enumerate(dl):
        with torch.autocast(device, dtype=amp, enabled=device == "cuda"):
            f = model.image_features(x.to(device, non_blocking=True))
        f = f.float()
        e = model.project(f).float()
        if raw is None:
            raw, emb = torch.empty(len(paths), f.shape[1]), torch.empty(len(paths), e.shape[1])
        raw[idx], emb[idx] = f.cpu(), e.cpu()
        if b % 20 == 0:
            print(f"    {min((b + 1) * batch_size, len(paths))}/{len(paths)} images "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return raw, emb


@torch.inference_mode()
def encode_texts(model, texts, device, batch_size=256):
    out = []
    for s in range(0, len(texts), batch_size):
        out.append(model.text(texts[s:s + batch_size]).float().cpu())
    return F.normalize(torch.cat(out), dim=-1)


# ----------------------------------------------------------------------------- stage 1: extract
def select_images(name, meta, mag):
    """BreakHis: keep one magnification (mag=0 keeps all). Every split is kept for all datasets."""
    if name == "breakhis" and mag:
        meta = meta[meta["magnification"] == mag].reset_index(drop=True)
    return meta


def split_counts(meta):
    return meta["split"].astype(str).str.lower().value_counts().to_dict() if "split" in meta.columns else {}


def extract_patch_dataset(model, name, root, out_dir, tf, args, device):
    out = out_dir / name
    f = out / f"{args.model_type}_{MODE}.pt"
    meta = INDEXERS[name](root)
    if meta.empty:
        print(f"  [{name}] no images found under {root}, skipping")
        return
    meta = select_images(name, meta, args.breakhis_mag)
    rel = [os.path.relpath(p, root) for p in meta["path"]]
    out.mkdir(parents=True, exist_ok=True)

    cached = torch.load(f, map_location="cpu") if f.exists() and not args.overwrite else None
    if cached is not None and cached.get("paths") == rel:
        meta.assign(path=rel).to_csv(out / "metadata.csv", index=False)
        print(f"  [{name}] {f.name} already holds these {len(rel)} images, reusing")
        return
    have = {q: i for i, q in enumerate(cached["paths"])} if cached is not None else {}
    todo = [i for i, q in enumerate(rel) if q not in have]
    print(f"  [{name}] {len(meta)} images {split_counts(meta) or ''}  labels {meta['label'].value_counts().to_dict()}"
          f"\n  [{name}] reusing {len(rel) - len(todo)} cached embeddings, embedding {len(todo)}")

    new_raw = new_emb = None
    if todo:
        check_transform(model, tf, meta["path"].iloc[todo[0]])
        new_raw, new_emb = encode_images(model, meta["path"].iloc[todo].tolist(), tf, device,
                                         args.batch_size, args.num_workers)
    ref_raw, ref_emb = (new_raw, new_emb) if todo else (cached["features"], cached["embeddings"])
    raw = torch.empty(len(rel), ref_raw.shape[1])
    emb = torch.empty(len(rel), ref_emb.shape[1])
    if todo:
        raw[todo], emb[todo] = new_raw, new_emb
    keep = [i for i, q in enumerate(rel) if q in have]
    if keep:
        src = [have[rel[i]] for i in keep]
        raw[keep], emb[keep] = cached["features"][src], cached["embeddings"][src]

    meta.assign(path=rel).to_csv(out / "metadata.csv", index=False)
    torch.save({"features": raw, "embeddings": emb, "labels": meta["label"].astype(str).tolist(),
                "paths": rel, "mode": MODE, "model": args.model_type, "split_counts": split_counts(meta),
                "breakhis_mag": args.breakhis_mag if name == "breakhis" else None}, f)
    print(f"  [{name}] saved {f}  features {tuple(raw.shape)}")


def extract_arch(model, subset, root, out_dir, tf, args, device):
    f = out_dir / "arch" / f"arch_{subset}_{args.model_type}_{args.arch_transform}.pt"
    if f.exists() and not args.overwrite:
        print(f"  [arch_{subset}] {f} exists, reusing")
        return f
    meta = read_arch(root)
    meta["caption"] = meta["caption"].fillna("").map(lambda t: " ".join(str(t).split()))
    meta = meta[meta["caption"] != ""].reset_index(drop=True)
    texts = list(dict.fromkeys(meta["caption"]))                # unique captions, first-seen order
    tix = {t: i for i, t in enumerate(texts)}
    img_to_text = torch.tensor([tix[c] for c in meta["caption"]], dtype=torch.long)
    print(f"  [arch_{subset}] images {len(meta):,}  unique captions {len(texts):,}")
    raw, emb = encode_images(model, meta["path"].tolist(), tf, device, args.batch_size, args.num_workers)
    txt = encode_texts(model, texts, device)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"img_features": raw, "img_embeddings": emb, "txt_embeddings": txt,
                "img_to_text": img_to_text, "texts": texts, "uuids": meta["uuid"].tolist(),
                "paths": [os.path.relpath(p, root) for p in meta["path"]], "subset": subset,
                "transform": args.arch_transform, "model": args.model_type}, f)
    print(f"  [arch_{subset}] saved {f}")
    return f


# ----------------------------------------------------------------------------- stage 2: evaluate
def balanced_acc(y, pred):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, pred))


def _bacc_fast(y, pred, n_classes):
    """Balanced accuracy = mean recall over classes present in y (same as sklearn)."""
    n = np.bincount(y, minlength=n_classes)
    tp = np.bincount(y[y == pred], minlength=n_classes)
    m = n > 0
    return float((tp[m] / n[m]).mean())


def bootstrap_std(y, pred, n, n_classes, seed=0):
    if n <= 0 or len(y) == 0:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            vals.append(_bacc_fast(y[i], pred[i], n_classes))
    return float(np.std(vals)) if vals else None


def metrics(y, pred, labels, n_boot):
    from sklearn.metrics import f1_score
    return {"n": int(len(y)), "balanced_acc": balanced_acc(y, pred), "acc": float((pred == y).mean()),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "bootstrap_std": bootstrap_std(y, pred, n_boot, len(labels)),
            "per_class_recall": {labels[c]: float((pred[y == c] == c).mean())
                                 for c in range(len(labels)) if (y == c).any()}}


def task_prompts(task, organ_prefix):
    descs = CLASSES[task]
    if organ_prefix:
        descs = {lab: [f"{ORGAN[task]} tissue, {d}" for d in ds] for lab, ds in descs.items()}
    return {lab: [t.format(d) for d in ds for t in TEMPLATES] for lab, ds in descs.items()}


def class_embeddings(model, prompts, device):
    """Encode + normalise every prompt, average per class, renormalise (prompt ensembling,
    as in train_projection.zero_shot and CONCH's zero_shot_classifier)."""
    cls = []
    for lab in prompts:
        z = encode_texts(model, prompts[lab], device)
        cls.append(F.normalize(z.mean(0), dim=-1))
    return torch.stack(cls)


def zero_shot(model, out_dir, run_dir, device, args):
    from sklearn.metrics import confusion_matrix
    results, prompt_log = {}, {}
    for task, (folder, label_col) in TASKS.items():
        f = out_dir / folder / f"{args.model_type}_{MODE}.pt"
        if not f.exists():
            continue
        meta = pd.read_csv(out_dir / folder / "metadata.csv")
        d = torch.load(f, map_location="cpu")
        emb = d["embeddings"].float()
        if len(meta) != len(emb):
            raise SystemExit(f"[{task}] metadata.csv has {len(meta)} rows, {f.name} has {len(emb)}")
        if label_col not in meta.columns:
            print(f"  [{task}] no '{label_col}' column, skipping")
            continue
        prompts = task_prompts(task, args.organ_prefix)
        prompt_log[task] = prompts
        labels = list(prompts)
        y_str = meta[label_col].astype(str).values
        unknown = set(y_str) - set(labels)
        if unknown:
            raise SystemExit(f"[{task}] labels {unknown} have no prompts in zeroshot_prompts.py")
        y = np.array([labels.index(s) for s in y_str])
        cls = class_embeddings(model, prompts, device).cpu()
        pred = (emb @ cls.t()).argmax(1).numpy()

        # BreakHis: keep one magnification (also handles older caches holding every magnification)
        mag = meta["magnification"].values if "magnification" in meta.columns else None
        sel = np.ones(len(y), bool)
        if mag is not None and args.breakhis_mag:
            sel = mag == args.breakhis_mag
            if not sel.any():
                raise SystemExit(f"[{task}] no {args.breakhis_mag}X images in {f}")
        y, pred = y[sel], pred[sel]
        mag = mag[sel] if mag is not None else None

        # groups: official splits (MHIST, BRACS) + everything pooled
        groups = {}
        if folder in SPLIT_DATASETS and "split" in meta.columns:
            sp = meta["split"].astype(str).str.lower().values[sel]
            groups = {g: sp == g for g in SPLIT_ORDER if (sp == g).any()}
        groups["all"] = np.ones(len(y), bool)
        head = "test" if "test" in groups else "all"

        r = {"headline_split": head, "splits": {g: metrics(y[m], pred[m], labels, args.bootstrap)
                                                for g, m in groups.items()}}
        r.update({k: v for k, v in r["splits"][head].items()})        # top level = headline split
        if mag is not None:
            r["magnification"] = f"{args.breakhis_mag}X" if args.breakhis_mag else "all"
            if len(set(mag)) > 1:
                r["balanced_acc_by_magnification"] = {f"{m}X": balanced_acc(y[mag == m], pred[mag == m])
                                                      for m in sorted(set(mag))}
        results[key(task)] = r

        for g, m in groups.items():
            cm = confusion_matrix(y[m], pred[m], labels=range(len(labels)))
            with open(run_dir / f"confusion_{task}_{g}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["true\\pred"] + labels)
                for lab, row in zip(labels, cm):
                    w.writerow([lab] + row.tolist())
        tag = f" {args.breakhis_mag}X" if mag is not None and args.breakhis_mag else ""
        for i, g in enumerate([head] + [g for g in groups if g != head]):
            m = r["splits"][g]
            sd = m["bootstrap_std"]
            print(f"  {task if i == 0 else '':16s} {g:5s}{tag:4s} n={m['n']:5d}  bal_acc {m['balanced_acc']:.4f}"
                  + (f" ± {sd:.4f}" if sd is not None else "") + ("   <- headline" if i == 0 and len(groups) > 1 else ""))
    (run_dir / "prompts.json").write_text(json.dumps(prompt_log, indent=1))
    return results


def retrieval_metrics(img, txt, gt, ks=(1, 5, 10)):
    """Recall@k both ways; a caption can have several correct images (same rule as
    train_projection.retrieval_metrics: ties count against)."""
    sim = img @ txt.t()
    out = {}
    for name, s, g in (("i2t", sim, gt), ("t2i", sim.t(), gt.t())):
        best = s.masked_fill(~g, -float("inf")).max(1).values
        rank = ((s >= best[:, None]) & ~g).sum(1)
        for k in ks:
            out[f"{name}_R@{k}"] = (rank < k).float().mean().item()
    out["mean_recall"] = float(np.mean(list(out.values())))
    return out


def arch_retrieval(files):
    out = {}
    for f in files:
        d = torch.load(f, map_location="cpu")
        img, txt = d["img_embeddings"].float(), d["txt_embeddings"].float()
        gt = torch.zeros(len(img), len(txt), dtype=torch.bool)
        gt[torch.arange(len(img)), d["img_to_text"]] = True
        r = retrieval_metrics(img, txt, gt)
        r.update(n_images=len(img), n_texts=len(txt))
        out[f"arch_{d['subset']}"] = r
        print(f"  arch_{d['subset']:10s} images {len(img):5d} texts {len(txt):5d}  "
              + "  ".join(f"{k} {v:.4f}" for k, v in r.items() if "R@" in k))
    return out


def summary_row(run, args, zs, retr):
    """<task>/<mode>_bal_acc = headline split (test for MHIST/BRACS, as in summary_eval.csv);
    _bal_acc_<split> for the other splits and the pooled 'all'. BreakHis columns carry the
    magnification suffix (_bal_acc_40X), like the UNI2-h summary."""
    row = {"run": run, "model": args.model_type, "organ_prefix": args.organ_prefix,
           "arch_transform": args.arch_transform, "breakhis_mag": args.breakhis_mag}
    for k, v in zs.items():
        sfx = f"_{v['magnification']}" if v.get("magnification", "all") != "all" else ""
        row[f"{k}_bal_acc{sfx}"] = round(v["balanced_acc"], 4)
        for g, m in v["splits"].items():
            if g != v["headline_split"]:
                row[f"{k}_bal_acc{sfx}_{g}"] = round(m["balanced_acc"], 4)
    keys = [key(t) for t in STD_MEAN]
    if all(k in zs for k in keys):
        bh = f"_bh{args.breakhis_mag}X" if args.breakhis_mag else ""
        row[f"zs_mean_std_bal_acc{bh}"] = round(float(np.mean([zs[k]["balanced_acc"] for k in keys])), 4)
    for n, r in retr.items():
        row.update({f"{n}_{k}": round(v, 4) for k, v in r.items() if "R@" in k})
    return row


def append_csv(path, row):
    old = list(csv.DictReader(open(path))) if path.exists() else []
    fields = list(dict.fromkeys([k for r in old for k in r] + list(row)))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(old + [row])


# ----------------------------------------------------------------------------- main
def main(adapter, description=None):
    p = argparse.ArgumentParser(description=description or __doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=adapter.default,
                   help=f"weights: local folder (offline compute nodes) or hub id (default {adapter.default})")
    p.add_argument("--out-dir", required=True)
    for ds in INDEXERS:
        p.add_argument(f"--{ds}-root")
    p.add_argument("--arch", action="append", default=[], metavar="SUBSET=ROOT",
                   help="ARCH subset folder holding captions.json + images/, e.g. pubmed=/x/pubmed_set "
                        "(repeatable)")
    p.add_argument("--arch-transform", choices=["resizecrop", "resize"], default="resizecrop",
                   help="resizecrop = standard eval transform; resize = whole image squashed to SxS, "
                        "as extract_arch_features.py does for UNI2-h")
    p.add_argument("--breakhis-mag", type=int, default=40,
                   help="BreakHis magnification kept for extraction and scoring (0 = all magnifications)")
    p.add_argument("--organ-prefix", action="store_true",
                   help="prepend '<organ> tissue, ' to every class name (tip from the CONCH-Z card)")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the std (0 = off)")
    p.add_argument("--eval-only", action="store_true", help="skip image extraction, use cached features")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--name", default=None, help="run label in summary_zeroshot.csv")
    args = p.parse_args()
    args.model_type = adapter.name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  loading {args.model_type} from {args.model}", flush=True)
    model = adapter(args.model, device)
    tf, size, mean, std = resizecrop_transform(model)
    print(f"input {size}x{size}, mean {mean}, std {std}\nmodel eval transform = {model.eval_transform}")

    arch_files = []
    arch_specs = [a.split("=", 1) for a in args.arch]
    if not args.eval_only:
        print("\n== extracting image features")
        for ds in INDEXERS:
            root = getattr(args, f"{ds}_root")
            if root:
                extract_patch_dataset(model, ds, root, out_dir, tf, args, device)
    arch_tf = tf if args.arch_transform == "resizecrop" else resize_transform(size, mean, std)
    for subset, root in arch_specs:
        cached = out_dir / "arch" / f"arch_{subset}_{args.model_type}_{args.arch_transform}.pt"
        if args.eval_only and cached.exists():
            arch_files.append(cached)
        else:
            arch_files.append(extract_arch(model, subset, root, out_dir, arch_tf, args, device))

    run = args.name or f"{args.model_type}{'_organ' if args.organ_prefix else ''}_{datetime.now():%m%d-%H%M}"
    run_dir = out_dir / run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    print("\n== zero-shot classification (balanced accuracy)")
    zs = zero_shot(model, out_dir, run_dir, device, args)
    retr = {}
    if arch_files:
        print("\n== ARCH cross-modal retrieval")
        retr = arch_retrieval(arch_files)
    (run_dir / "results.json").write_text(json.dumps({"zero_shot": zs, "retrieval": retr}, indent=2))
    append_csv(out_dir / "summary_zeroshot.csv", summary_row(run, args, zs, retr))
    print(f"\nresults in {run_dir}; summary row appended to {out_dir / 'summary_zeroshot.csv'}")

