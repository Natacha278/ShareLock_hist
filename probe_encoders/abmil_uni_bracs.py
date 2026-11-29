#!/usr/bin/env python
"""
Supervised slide-level baseline on BRACS: gated ABMIL on frozen UNI2-h patch features (TRIDENT),
official train / val / test split, 7 subtypes and/or 3 groups, several seeds.

Labels and split come from the official WSI folder layout
    BRACS_WSI/<train|val|test>/Group_<BT|AT|MT>/Type_<N|PB|UDH|FEA|ADH|DCIS|IC>/BRACS_<id>.svs
(--wsi-root), or from a CSV with columns slide_id,label,split (--labels; label = 7-class subtype code).
The index read from --wsi-root is saved as <run>/labels.csv, which can be reused with --labels later
(no need to touch the slides again).
    7class: N PB UDH FEA ADH DCIS IC
    3class: benign (N PB UDH) / atypical (FEA ADH) / malignant (DCIS IC)  (same grouping as the RoI benchmark)

Protocol (UNI-style ABMIL defaults, all configurable):
  * gated ABMIL (Ilse et al. 2018 / CLAM-SB): Linear 1536->512 + ReLU + dropout, gated attention (256),
    attention-weighted mean, linear classifier
  * batch size 1 (one whole slide per step, all patches), AdamW lr 1e-4, wd 1e-5, cosine schedule, 20 epochs
  * class-balanced sampling of training slides (--balance sampler; or class-weighted loss, or none)
  * model selection on the official VAL split only (--select val_loss | val_bacc | last); TEST is evaluated
    once per run with the selected weights
  * one run per (task, seed); test metrics are averaged over seeds (mean +- std)

Metrics: balanced accuracy (main), macro-F1, weighted F1, accuracy, macro one-vs-rest AUC, Cohen's
kappa, per-class recall, confusion matrix.

Features: --features-dir holds TRIDENT <slide_id>.h5 (dataset 'features' [N, 1536]) or fp16 <slide_id>.npy
copies from stage_bags.py (preferred when both exist). Everything is loaded once (--cache cpu, ~2 bytes x
patches x 1536 per slide; --cache gpu puts the bags on the GPU, fastest if they fit) and reused for all
tasks and seeds; --cache none reads from disk every time (slow on Lustre: stage to $SLURM_TMPDIR first).

Everything for one invocation goes to <runs-dir>/<run-name>/:
  config.json, labels.csv
  <task>/seed<k>/train_log.csv        per epoch: train loss, val loss / metrics, learning rate
  <task>/seed<k>/model_best.pt        selected weights + model config
  <task>/seed<k>/test_predictions.csv slide_id, label, prediction, class probabilities
  <task>/seed<k>/test_metrics.json, confusion_test.csv
  results.json                        per task: every seed + mean / std over seeds
and one row per task is appended to <runs-dir>/summary_abmil_bracs.csv.

Example (bags are read once, so the TRIDENT folder on scratch can be used directly):
  python slide_training/train_abmil_bracs.py \
      --features-dir $SCRATCH/bracs_trident/20x_256px_0px_overlap/features_uni_v2 \
      --wsi-root $SCRATCH/bracs/BRACS_WSI \
      --tasks 3class,7class --seeds 0,1,2,3,4 --cache gpu \
      --runs-dir /project/rrg-josedolz/natgill/runs_abmil --run-name bracs_uni2h_abmil
  later runs: --labels <runs-dir>/bracs_uni2h_abmil/labels.csv instead of --wsi-root; for many runs, an
  fp16 copy made once with stage_bags.py (--src <features_uni_v2> --dst $SCRATCH/bracs_bags_fp16) loads
  about 2x faster.
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse
import csv
import json
import math
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUBTYPES = ["N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC"]
GROUPS = {"N": "benign", "PB": "benign", "UDH": "benign",
          "FEA": "atypical", "ADH": "atypical",
          "DCIS": "malignant", "IC": "malignant"}
TASKS = {"7class": SUBTYPES, "3class": ["benign", "atypical", "malignant"]}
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
        print(f"[labels] skipped {len(bad)} slides with no recognised subtype/split, e.g. {bad[:3]}")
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


def task_label(subtype, task):
    return TASKS[task].index(subtype if task == "7class" else GROUPS[subtype])


# ----------------------------------------------------------------------------- features
def feature_files(features_dir):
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


class Bags:
    """slide_id -> fp16 tensor [N, D], loaded once (cpu / gpu) or on demand (none)."""

    def __init__(self, features_dir, slide_ids, cache="cpu", device="cpu"):
        self.dir, self.cache, self.device = features_dir, cache, device
        self.ext = feature_files(features_dir)
        missing = [s for s in slide_ids if s not in self.ext]
        if missing:
            raise FileNotFoundError(f"{len(missing)} slides have no feature file in {features_dir}, e.g. {missing[:5]}")
        self.data = {}
        if cache != "none":
            t0, nbytes = time.time(), 0
            for i, s in enumerate(slide_ids):
                x = read_bag(features_dir, s, self.ext[s])
                if x.shape[0] == 0:
                    raise ValueError(f"{s}: empty bag")
                self.data[s] = x.to(device) if cache == "gpu" else x
                nbytes += x.numel() * 2
                if (i + 1) % 100 == 0 or i + 1 == len(slide_ids):
                    print(f"  loaded {i + 1}/{len(slide_ids)} bags, {nbytes / 1e9:.1f} GB "
                          f"({time.time() - t0:.0f} s)", flush=True)
        self.dim = self.get(slide_ids[0]).shape[1]

    def get(self, s):
        if s in self.data:
            return self.data[s]
        return read_bag(self.dir, s, self.ext[s])


# ----------------------------------------------------------------------------- model
class ABMIL(nn.Module):
    """Gated attention MIL (Ilse et al. 2018), CLAM-SB sizes: in_dim -> hid, attention attn_dim."""

    def __init__(self, in_dim, n_classes, hid=512, attn_dim=256, dropout=0.25, gated=True):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(dropout))
        self.attn_a = nn.Sequential(nn.Linear(hid, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attn_b = nn.Sequential(nn.Linear(hid, attn_dim), nn.Sigmoid(), nn.Dropout(dropout)) if gated else None
        self.attn_c = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hid, n_classes)

    def forward(self, x):
        """x [N, in_dim] (one slide) -> logits [n_classes], attention [N]."""
        h = self.fc(x.float())     # bags are fp16; autocast (GPU) runs the matmuls in bf16 anyway
        a = self.attn_a(h)
        if self.attn_b is not None:
            a = a * self.attn_b(h)
        w = self.attn_c(a).squeeze(-1).float().softmax(0)
        z = (w[:, None] * h.float()).sum(0)
        return self.classifier(z), w


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y, prob, n_classes):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                                 confusion_matrix, f1_score, recall_score, roc_auc_score)
    y, prob = np.asarray(y), np.asarray(prob, dtype=np.float64)
    pred = prob.argmax(1)
    labels = list(range(n_classes))
    m = {
        "bacc": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro", labels=labels, zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", labels=labels, zero_division=0),
        "acc": accuracy_score(y, pred),
        "kappa": cohen_kappa_score(y, pred, labels=labels),
    }
    try:
        prob = prob / prob.sum(1, keepdims=True)
        m["auc_macro"] = roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=labels)
    except ValueError:            # a class absent from y
        m["auc_macro"] = float("nan")
    m["recall_per_class"] = recall_score(y, pred, average=None, labels=labels, zero_division=0).tolist()
    m["confusion"] = confusion_matrix(y, pred, labels=labels).tolist()
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


@torch.no_grad()
def evaluate(model, bags, slide_ids, y, n_classes, device, amp):
    model.eval()
    probs, losses = [], []
    for s, t in zip(slide_ids, y):
        x = bags.get(s).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, _ = model(x)
        logits = logits.float()
        losses.append(F.cross_entropy(logits[None], torch.tensor([t], device=device)).item())
        probs.append(logits.softmax(-1).cpu().numpy())
    probs = np.stack(probs)
    m = compute_metrics(y, probs, n_classes)
    m["loss"] = float(np.mean(losses))
    return m, probs


# ----------------------------------------------------------------------------- one run
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(task, seed, data, bags, args, device, out_dir):
    set_seed(seed)
    classes = TASKS[task]
    n_classes = len(classes)
    ids = {sp: [r["slide_id"] for r in data if r["split"] == sp] for sp in ("train", "val", "test")}
    ys = {sp: [task_label(r["label"], task) for r in data if r["split"] == sp] for sp in ("train", "val", "test")}
    y_tr = np.array(ys["train"])
    counts = np.bincount(y_tr, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"{task}: classes without training slides: {[c for c, n in zip(classes, counts) if n == 0]}")

    model = ABMIL(bags.dim, n_classes, hid=args.hidden, attn_dim=args.attn_dim, dropout=args.dropout,
                  gated=not args.no_gate).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(y_tr) / args.accum)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, (st + 1) / max(1, args.warmup_steps)) * 0.5 * (1 + math.cos(math.pi * min(st, total) / total))
        if args.schedule == "cosine" else 1.0)
    class_w = torch.tensor(len(y_tr) / (n_classes * counts), dtype=torch.float32, device=device)
    loss_w = class_w if args.balance == "loss" else None
    sample_p = (1.0 / counts[y_tr]) / (1.0 / counts[y_tr]).sum()
    rng = np.random.default_rng(seed)

    log_path = out_dir / "train_log.csv"
    log_cols = ["epoch", "train_loss", "lr", "val_loss", "val_bacc", "val_f1_macro", "val_auc_macro", "time_s"]
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(log_cols)

    best, best_state, best_epoch = None, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        if args.balance == "sampler":
            order = rng.choice(len(y_tr), size=len(y_tr), replace=True, p=sample_p)
        else:
            order = rng.permutation(len(y_tr))
        run_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for k, i in enumerate(order):
            x = bags.get(ids["train"][i]).to(device, non_blocking=True)
            if args.max_patches and x.shape[0] > args.max_patches:
                x = x[torch.randperm(x.shape[0], device=x.device)[:args.max_patches]]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                logits, _ = model(x)
            loss = F.cross_entropy(logits.float()[None], torch.tensor([y_tr[i]], device=device), weight=loss_w)
            (loss / args.accum).backward()
            run_loss += loss.item()
            if (k + 1) % args.accum == 0 or k + 1 == len(order):
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        val, _ = evaluate(model, bags, ids["val"], ys["val"], n_classes, device, args.amp)
        row = [epoch, run_loss / len(order), opt.param_groups[0]["lr"], val["loss"], val["bacc"],
               val["f1_macro"], val["auc_macro"], time.time() - t0]
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow(row)
        print(f"  [{task} seed{seed}] ep {epoch:2d}  train {row[1]:.4f}  val loss {val['loss']:.4f}  "
              f"bacc {val['bacc']:.3f}  f1 {val['f1_macro']:.3f}  auc {val['auc_macro']:.3f}  ({row[-1]:.0f} s)", flush=True)

        score = {"val_loss": -val["loss"], "val_bacc": val["bacc"], "last": epoch}[args.select]
        if epoch >= args.min_epochs and (best is None or score > best):
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    cfg = dict(in_dim=bags.dim, n_classes=n_classes, hid=args.hidden, attn_dim=args.attn_dim,
               dropout=args.dropout, gated=not args.no_gate)
    torch.save({"state_dict": best_state, "config": cfg, "classes": classes, "epoch": best_epoch,
                "task": task, "seed": seed}, out_dir / "model_best.pt")

    val, _ = evaluate(model, bags, ids["val"], ys["val"], n_classes, device, args.amp)
    test, probs = evaluate(model, bags, ids["test"], ys["test"], n_classes, device, args.amp)
    with open(out_dir / "test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_id", "label", "prediction"] + [f"p_{c}" for c in classes])
        for s, t, p in zip(ids["test"], ys["test"], probs):
            w.writerow([s, classes[t], classes[int(p.argmax())]] + [f"{v:.5f}" for v in p])
    with open(out_dir / "confusion_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ pred"] + classes)
        for c, r in zip(classes, test["confusion"]):
            w.writerow([c] + r)
    res = {"task": task, "seed": seed, "best_epoch": best_epoch, "val": val, "test": test}
    with open(out_dir / "test_metrics.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"  [{task} seed{seed}] selected epoch {best_epoch} ({args.select})  TEST bacc {test['bacc']:.3f}  "
          f"f1 {test['f1_macro']:.3f}  auc {test['auc_macro']:.3f}  acc {test['acc']:.3f}", flush=True)
    return res


# ----------------------------------------------------------------------------- main
SCALARS = ["bacc", "f1_macro", "f1_weighted", "acc", "auc_macro", "kappa"]


def aggregate(runs):
    out = {}
    for k in SCALARS:
        v = np.array([r["test"][k] for r in runs], dtype=float)
        out[k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "values": v.tolist()}
    return out


def append_summary(path, row):
    """Append one row; rewrite the header once if columns changed (same rule as train_projection.py)."""
    path = Path(path)
    fields = list(row)
    if path.exists():
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            old, rows = reader.fieldnames or [], list(reader)
        if old != fields:
            fields = fields + [f for f in old if f not in fields]
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
                w.writeheader()
                w.writerows(rows)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", required=True, help="TRIDENT features_uni_v2/ (.h5) or stage_bags.py output (.npy)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--wsi-root", help="BRACS_WSI folder (official train/val/test layout)")
    g.add_argument("--labels", help="CSV slide_id,label,split (e.g. labels.csv of a previous run)")
    p.add_argument("--tasks", default="3class,7class")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--cache", choices=["cpu", "gpu", "none"], default="cpu")
    # model
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--attn-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--no-gate", action="store_true", help="plain (non-gated) attention")
    # optimisation
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--accum", type=int, default=1, help="slides per optimisation step (gradient accumulation)")
    p.add_argument("--grad-clip", type=float, default=0.0, help="0 = off")
    p.add_argument("--max-patches", type=int, default=0, help="random patches per training slide (0 = all); eval always uses all")
    p.add_argument("--balance", choices=["sampler", "loss", "none"], default="sampler")
    p.add_argument("--select", choices=["val_loss", "val_bacc", "last"], default="val_loss")
    p.add_argument("--min-epochs", type=int, default=1, help="ignore earlier epochs for model selection")
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast on GPU")
    # output
    p.add_argument("--runs-dir", default="runs_abmil")
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in TASKS:
            p.error(f"unknown task {t!r}; choose from {list(TASKS)}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.cache == "gpu" and device.type != "cuda":
        print("no GPU: --cache gpu -> cpu")
        args.cache = "cpu"
    args.amp = device.type == "cuda" and not args.no_amp

    run_name = args.run_name or f"bracs_abmil_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(args.runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # labels
    rows = index_bracs_wsi(args.wsi_root) if args.wsi_root else read_labels(args.labels)
    if not rows:
        raise SystemExit("no labelled slides found")
    with open(run_dir / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["slide_id", "label", "split"])
        w.writeheader()
        w.writerows(rows)
    have = feature_files(args.features_dir)
    missing = [r["slide_id"] for r in rows if r["slide_id"] not in have]
    if missing:
        print(f"WARNING: {len(missing)} labelled slides have no features and are dropped: {missing[:10]}")
        rows = [r for r in rows if r["slide_id"] in have]
    print(f"{len(rows)} slides with labels and features")
    for sp in ("train", "val", "test"):
        sub = [r["label"] for r in rows if r["split"] == sp]
        print(f"  {sp:5s} {len(sub):4d}  " + "  ".join(f"{c}:{sub.count(c)}" for c in SUBTYPES))

    config = {**vars(args), "tasks": tasks, "seeds": seeds, "run_dir": str(run_dir), "device": str(device),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch": torch.__version__, "host": platform.node(), "n_slides": len(rows),
              "n_missing_features": len(missing), "started": datetime.now().isoformat(timespec="seconds")}
    with open(run_dir / "config.json", "w") as fh:
        json.dump(config, fh, indent=2)

    print(f"loading bags (cache={args.cache}) ...", flush=True)
    bags = Bags(args.features_dir, [r["slide_id"] for r in rows], cache=args.cache, device=device)

    results = {}
    for task in tasks:
        runs = []
        for seed in seeds:
            out = run_dir / task / f"seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            runs.append(train_one(task, seed, rows, bags, args, device, out))
        agg = aggregate(runs)
        results[task] = {"classes": TASKS[task], "test_mean_std": agg, "runs": runs}
        print(f"== {task}: TEST over {len(seeds)} seeds  " +
              "  ".join(f"{k} {agg[k]['mean']:.3f}+-{agg[k]['std']:.3f}" for k in SCALARS), flush=True)
        summary = {"run": run_name, "task": task, "n_seeds": len(seeds), "features_dir": args.features_dir,
                   "select": args.select, "balance": args.balance, "epochs": args.epochs, "lr": args.lr,
                   "max_patches": args.max_patches,
                   **{f"test_{k}_mean": round(agg[k]["mean"], 4) for k in SCALARS},
                   **{f"test_{k}_std": round(agg[k]["std"], 4) for k in SCALARS},
                   "date": datetime.now().isoformat(timespec="seconds")}
        append_summary(Path(args.runs_dir) / "summary_abmil_bracs.csv", summary)
        with open(run_dir / "results.json", "w") as fh:      # rewritten after each task (partial results kept)
            json.dump(results, fh, indent=2)
    print(f"done -> {run_dir}")


if __name__ == "__main__":
    main()