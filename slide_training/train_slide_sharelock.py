#!/usr/bin/env python
"""
SLIDE-LEVEL SHARELOCK: a small text map into a FROZEN slide space, trained on slide-report pairs.

Phase 1 works because two frozen spaces (UNI2-h patches, sentence-encoder captions) already share structure and a
small map between them is learnable from few pairs. This script repeats that one level up:

    frozen slide space   v_s = E(patches of slide s)          computed ONCE, cached as one vector per slide
    frozen text space    t_s = report features                (extract_report_features.py, same encoder as Phase 1)
    trained              g: t -> slide space                  (residual adapter on the Phase-1 map by default)
    loss                 symmetric InfoNCE between g(t_s) and v_s over a batch of slides (+ optional anchors)

The supervision unit is the one the data actually has: one report <-> one slide. Nothing is trained on the image
side and no patch-level pseudo-label is ever made, so there is no self-confirmation and no price of NULL.

SLIDE SPACE (--slide-embed)
  mean   mean of the L2-normalised patch features, renormalised. Lives IN the patch space, so the Phase-1 projector
         applies unchanged: epoch 0 is the training-free baseline "Phase-1 text map vs mean slide embedding".
  proto  composition over --n-prototypes spherical k-means prototypes of training patches (hard or soft
         assignment, sqrt / Hellinger, renormalised). A new space: the head is trained from scratch (--head fresh).
  file   precomputed slide vectors only (--slide-feats): e.g. a self-supervised aggregator run elsewhere, or a
         corpus kept as slide vectors to save disk (HISTAI / GTEx). Patch features are then not needed at all.
  --save-slide-feats writes the vectors (+ prototypes, + the Phase-1 patch top-j logits used by the fusion) so
  later runs need only that file: a few KB per slide instead of tens of MB.

HEAD (--head)
  residual (default, slide space = patch space): g(t) = f0(t) + U(act(D(x))), f0 = the FROZEN Phase-1 MLP,
           x = f0(t) (--adapter-input base) or t (text); U zero-initialised, so epoch 0 == Phase 1 exactly. The
           Phase-1 head itself is never modified: patch-level use (MIL pipelines, patch zero-shot) keeps f0.
  full     the Phase-1 MLP itself is fine-tuned (exported in train_projection format, *_projection.pt).
  fresh    a new MLP (required for --slide-embed proto; optional otherwise).

TEXT (--text-source, --txt-view)
  report   the slide's report: full-report embedding, mean of sentence embeddings, or 'all' (one view drawn per
           step among full / sentmean / every --txt-extra-feats file, e.g. LLM rewrites in the same format).
  label    ORACLE: the report is replaced by a class prompt of the slide's TCGA project (PROJECT_CLASSES x
           TEMPLATES, one drawn per step). The ceiling of what any report-parsing method can give this map.
           --shuffle-labels permutes the labels within each organ (control: same text distribution, no signal).

NEGATIVES (--batch-organ, --false-neg)
  same-organ batches make the map learn subtypes rather than organ identity. --false-neg removes in-batch
  "negatives" that are probably positives: 'project' (same TCGA project; metadata, i.e. oracle-flavoured),
  'text' (frozen report embeddings more similar than the --fn-quantile of all pairs; report-only), 'none'.

ANCHORS (only when the slide space is the patch space)
  --quilt-weight: Phase-1 caption InfoNCE on the trained head (keeps the prompt register usable);
  --anchor-weight: mean (1 - cos(g(q), f0(q))) on Quilt captions (distillation towards Phase 1).

EVALUATION (zero-shot, CONCH prompt ensembling: zeroshot_prompts.TEMPLATES x class synonyms)
  slide       cos(v_s, g(class prompt)) -- the new slide-level protocol
  patch_topK  MI-Zero top-K pooling of patch cosines with the FROZEN Phase-1 head (the current baseline;
              --fusion-k, default 10: reproduces slide_zs_*_top10 of eval_slide_zeroshot.py)
  fusedA      A * log softmax(slide) + (1 - A) * log softmax(patch_topK), for every A in --fusion-alphas
  on TCGA (lung, kidney, brain, pancancer; patient-level split as every other script) and BRACS WSIs (3 / 7
  classes), balanced accuracy and ROC AUC for each. Patch zero-shot / ARCH / Quilt retrieval of the trained head
  (patch space only) measure how far the map moved in the patch space.
  --holdout-projects (e.g. KIRC,KIRP,KICH): those slides are removed from training AND from model selection, so
  their task measures zero-shot transfer to classes the map never saw described.
  --max-train-slides N: nested random subsets of the training slides (same permutation for every N, from
  --subset-seed): the data-efficiency curve.

MODEL SELECTION (--select): guarded (default) = mean over TCGA validation tasks of --select-metric (auc by
default: accuracy moves with prompt calibration, AUC does not) for --select-head, rejecting epochs whose Quilt
retrieval fell more than --quilt-drop below epoch 0 (patch space + --pairs only; otherwise unguarded);
slide_zs_val (no guard), val_recall (report -> slide retrieval on validation), last.

Outputs in <runs-dir>/<run-name>_MMDD-HHMM/: config.json, train_log.csv, model_best.pt / model_last.pt
(+ *_projection.pt for --head full), slide_zs/<split>_epoch<e>/ and bracs_zs/epoch<e>/ (metrics, confusions),
prototypes.pt (proto), results.json; one row appended to <runs-dir>/summary_slide_sharelock.csv.

Examples:
  # 1) training-free baseline + residual adapter, mean slide space (epoch 0 = Phase 1 on mean slide vectors)
  python train_slide_sharelock.py --features-dir $SLURM_TMPDIR/bags \
    --txt-feats .../tcga_reports_BioLORD-2023.pt --init-txt-from .../runs/<quilt run>/model_best.pt \
    --txt-model .../weights/BioLORD-2023 --pairs .../quilt_pairs_t05_biolord.pt \
    --test-feats .../features/uni2h --arch-feats .../arch_pubmed.pt .../arch_books.pt \
    --bracs-features-dir ... --bracs-labels .../labels.csv \
    --save-slide-feats $SCRATCH/slide_feats_mean_uni2h.pt --run-name ssl_mean_residual
  # 2) later runs from the cached vectors only (no patch features read), oracle text, same-organ batches
  python train_slide_sharelock.py --slide-feats $SCRATCH/slide_feats_mean_uni2h.pt --slide-embed file \
    --txt-feats ... --init-txt-from ... --txt-model ... --pairs ... --bracs-labels .../labels.csv \
    --text-source label --batch-organ same --run-name ssl_oracle
  # 3) data-efficiency curve: --max-train-slides 1000 / 2000 / 4000 / 0, seeds 0-2
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse
import csv
import json
import math
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from eval_slide_zeroshot import (BRACS_CLASSES, METRICS, PROJECT_CLASSES, TCGA_TASKS, add_bracs_args, bracs_tasks_of,
                                 build_tasks, conch_metrics, label_of, topj_pool)

import pathlib, sys  # noqa: E401  (shared modules live in ../utils)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "utils"))

from projection import MLP, ProjectionModel, clip_loss
from quilt_pairs import QuiltPairs
from tcga_bags import TCGABags, collate_bags, split_of
from train_limit import lr_at, organ_of, set_seed
from train_limit_mix import quilt_batches
from train_projection import (add_zs_all_arg, append_summary, arch_retrieval, encode_prompts, load_text_encoder,
                              param_groups, patch_summary_cols, retrieval_metrics, zero_shot, zs_flat)
from train_slide_text import recall_from_logits, unique_dir
from zeroshot_prompts import TEMPLATES

SLIDE_FEATS_VERSION = 1


def l2n(x):
    return F.normalize(x.float(), dim=-1)


# ============================================================================ text tables
def load_text_tables(paths):
    """Merge one or more extract_report_features.py files -> dict of lists / tensors (+ 'corpus' per row)."""
    out = {"slide_ids": [], "barcodes": [], "projects": [], "texts": [], "corpus": [], "full": [], "sentmean": []}
    model = None
    for c, p in enumerate(paths):
        t = torch.load(p, map_location="cpu")
        n = len(t["slide_ids"])
        if model is not None and t.get("model") and t["model"] != model:
            raise SystemExit(f"{p} was encoded with {t['model']}, {paths[0]} with {model}")
        model = model or t.get("model")
        out["slide_ids"] += list(t["slide_ids"])
        out["barcodes"] += list(t.get("barcodes") or [s[:12] for s in t["slide_ids"]])
        out["projects"] += list(t.get("projects") or [""] * n)
        out["texts"] += list(t.get("texts") or [""] * n)
        out["corpus"] += [c] * n
        out["full"].append(t["features"].float())
        out["sentmean"].append(t["features_sentmean"].float() if "features_sentmean" in t else None)
    if len(set(out["slide_ids"])) != len(out["slide_ids"]):
        raise SystemExit("duplicate slide ids across --txt-feats files")
    out["full"] = torch.cat(out["full"])
    out["sentmean"] = torch.cat(out["sentmean"]) if all(s is not None for s in out["sentmean"]) else None
    out["model"] = model
    return out


def load_extra_views(paths, slide_ids):
    """--txt-extra-feats files ({slide_ids, features [N, D] or [N, V, D]}) -> list of ([S, D] tensor, [S] mask)."""
    row = {s: i for i, s in enumerate(slide_ids)}
    views = []
    for p in paths:
        t = torch.load(p, map_location="cpu")
        f = t["features"].float()
        f = f[:, None] if f.ndim == 2 else f
        for v in range(f.shape[1]):
            x = torch.zeros(len(slide_ids), f.shape[-1])
            m = torch.zeros(len(slide_ids), dtype=torch.bool)
            for j, s in enumerate(t["slide_ids"]):
                if s in row:
                    x[row[s]], m[row[s]] = f[j, v], True
            views.append((x, m))
        print(f"extra text views from {p}: {f.shape[1]} view(s), {int(views[-1][1].sum()):,} slides matched")
    return views


# ============================================================================ slide space
class PatchSample(Dataset):
    """n random patches of each slide of a TCGABags (for the k-means of --slide-embed proto)."""

    def __init__(self, bags, idx, n, seed):
        self.bags, self.idx, self.n, self.seed = bags, list(idx), n, seed

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        x = self.bags.read(self.idx[k], mmap=True)
        if x.ndim == 3:
            x = x[0]
        if len(x) > self.n:
            rng = np.random.default_rng([self.seed, self.idx[k]])
            x = x[np.sort(rng.choice(len(x), self.n, replace=False))]
        return torch.from_numpy(np.array(x, dtype=np.float32))


@torch.no_grad()
def spherical_kmeans(x, k, iters, seed, device, chunk=65536):
    """x [M, D] (L2-normalised) -> centroids [k, D] (L2-normalised). Empty clusters are re-seeded."""
    g = torch.Generator().manual_seed(seed)
    x = x.to(device)
    c = x[torch.randperm(len(x), generator=g)[:k].to(device)].clone()
    for it in range(iters):
        assign = torch.cat([(x[s:s + chunk] @ c.t()).argmax(1) for s in range(0, len(x), chunk)])
        new = torch.zeros_like(c).index_add_(0, assign, x)
        cnt = torch.bincount(assign, minlength=k)
        empty = cnt == 0
        c = torch.where(empty[:, None], c, l2n(new))
        if empty.any():
            c[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=g).to(device)]
    return c


class SlideEmbedder:
    def __init__(self, mode, centroids=None, proto_tau=0.0):
        self.mode, self.c, self.tau = mode, centroids, proto_tau

    @torch.no_grad()
    def __call__(self, x):
        """x [N, D] L2-normalised patches -> one slide vector (L2-normalised)."""
        if self.mode == "mean":
            return l2n(x.mean(0))
        s = x @ self.c.t()                                                            # proto
        h = s.div(self.tau).softmax(1).mean(0) if self.tau > 0 else \
            torch.bincount(s.argmax(1), minlength=len(self.c)).float() / len(x)
        return l2n(h.sqrt())


@torch.no_grad()
def embed_items(items, embedder, device, heads=(), ks=(10,)):
    """items: iterable of (key, patches [N, D]). -> keys, E [S, D'] (CPU fp32), {name: P [S, len(ks), C]}.
    heads: (name, W [D, C]) Phase-1 class matrices for the MI-Zero patch logits used by the baseline / fusion."""
    keys, E, P = [], [], {n: [] for n, _ in heads}
    t0 = time.time()
    for n_done, (key, x) in enumerate(items, 1):
        if len(x) == 0:
            continue
        x = l2n(x.to(device, non_blocking=True))
        if not torch.isfinite(x).all() or float(x.norm(dim=-1).max()) < 1e-6:
            continue
        keys.append(key)
        E.append(embedder(x).cpu())
        for name, W in heads:
            P[name].append(topj_pool(x @ W, ks).cpu())
        if n_done % 1000 == 0:
            print(f"  slide embeddings: {n_done} slides ({time.time() - t0:.0f}s)", flush=True)
    E = torch.stack(E) if E else torch.empty(0)
    return keys, E, {n: torch.stack(v) for n, v in P.items() if v}


def load_slide_feats(paths):
    """--slide-feats files -> (id -> vector, id -> {head: patch logits}, merged meta)."""
    vec, logits, meta = {}, {}, {}
    for p in paths:
        d = torch.load(p, map_location="cpu")
        for s, v in zip(d["slide_ids"], d["features"].float()):
            vec[s] = v
        for head, (ids, L) in d.get("patch_logits", {}).items():
            for s, l in zip(ids, L):
                logits.setdefault(s, {})[head] = l
        m = d.get("meta", {})
        for k in ("embed", "img_dim"):
            if k in meta and k in m and meta[k] != m[k]:
                raise SystemExit(f"--slide-feats files disagree on {k}: {meta[k]} vs {m[k]}")
        meta.update(m)
        if "centroids" in d:
            meta["centroids"] = d["centroids"]
        print(f"slide vectors from {p}: {len(d['slide_ids']):,} slides ({m.get('embed', '?')}, dim "
              f"{d['features'].shape[1]})", flush=True)
    return vec, logits, meta


# ============================================================================ text head
class SlideTextHead(nn.Module):
    """Text -> L2-normalised embedding in the slide space; same API as ProjectionModel for the zero-shot code."""

    def __init__(self, txt_dim, out_dim, head="residual", base=None, rank=64, adapter_input="base",
                 depth=2, width=1024, norm=True, dropout=0.0, init_temperature=0.07, learn_temperature=True):
        super().__init__()
        self.head, self.adapter_input = head, adapter_input
        if head == "residual":
            if base is None:
                raise ValueError("--head residual needs the Phase-1 MLP (--init-txt-from)")
            self.base = base
            for q in self.base.parameters():
                q.requires_grad_(False)
            d_in = out_dim if adapter_input == "base" else txt_dim
            self.down = nn.Linear(d_in, rank)
            self.act = nn.GELU()
            self.up = nn.Linear(rank, out_dim, bias=False)
            nn.init.zeros_(self.up.weight)                          # epoch 0 == Phase 1
        elif head == "full":
            if base is None:
                raise ValueError("--head full needs the Phase-1 MLP (--init-txt-from)")
            self.txt_proj = base
        else:
            self.txt_proj = MLP(txt_dim, out_dim, depth=depth, width=width, norm=norm, dropout=dropout)
        init = torch.tensor(math.log(1.0 / init_temperature))
        if learn_temperature:
            self.logit_scale = nn.Parameter(init)
        else:
            self.register_buffer("logit_scale", init)

    def raw(self, t):
        if self.head == "residual":
            if self.adapter_input == "base":
                with torch.no_grad():
                    h = self.base(t)
                return h + self.up(self.act(self.down(h)))
            with torch.no_grad():
                h = self.base(t)
            return h + self.up(self.act(self.down(t)))
        return self.txt_proj(t)

    def encode_text(self, t):
        return l2n(self.raw(t))

    def encode_image(self, x):
        return l2n(x)

    def scale(self):
        return self.logit_scale.clamp(max=math.log(100.0)).exp()

    @property
    def temperature(self):
        return 1.0 / float(self.scale())


def slide_nce(zt, zv, scale, drop=None):
    """Symmetric InfoNCE, row i of zt (text) matches row i of zv (slide). drop [B, B] bool: off-diagonal pairs
    removed from both denominators (probable false negatives)."""
    logits = scale * zt @ zv.t()
    if drop is not None:
        eye = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(drop & ~eye, float("-inf"))
    target = torch.arange(len(logits), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


@torch.no_grad()
def class_weights(model, bank, labels):
    """CONCH zero_shot_classifier on pre-encoded prompts: W [D, C], per-prompt normalised, averaged, renormalised."""
    return torch.stack([l2n(l2n(model.encode_text(bank[l])).mean(0)) for l in labels], dim=1)


@torch.no_grad()
def encode_class_bank(encoder, classnames, device):
    """{label: raw text features of every (synonym x template) prompt}, encoded once."""
    bank, prompts = {}, {}
    for lab, syn in classnames.items():
        prompts[lab] = [t.format(c) for c in syn for t in TEMPLATES]
        bank[lab] = encode_prompts(encoder, prompts[lab]).to(device).float()
    return bank, prompts


# ============================================================================ evaluation
def eval_tasks(tasks, S, P, scale_s, scale_p, alphas, patch_name, out_dir=None, verbose_tag=""):
    """tasks: {task: (labs, y_lab, rows, cols)} with rows into S [N, C_all] / P [N, C_all] (P may be None).
    -> {"<task>/<slide|patch_topK|fusedA>": metrics, "mean_<name>": bacc, "mean_<name>_auc": auc}"""
    results = {}
    for task, (labs, y_lab, rows, cols) in tasks.items():
        y = np.array([labs.index(l) for l in y_lab])
        r, c = torch.as_tensor(rows, dtype=torch.long), torch.as_tensor(cols, dtype=torch.long)
        s = S[r][:, c]
        blocks = [("slide", s, scale_s)]
        if P is not None:
            p = P[r][:, c]
            blocks.append((patch_name, p, scale_p))
            ls, lp = F.log_softmax(s * scale_s, 1), F.log_softmax(p * scale_p, 1)
            blocks += [(f"fused{a:g}", a * ls + (1 - a) * lp, 1.0) for a in alphas]
        for name, lg, sc in blocks:
            m, pred = conch_metrics(y, lg.numpy(), sc, len(labs))
            m["per_class_recall"] = {labs[k]: float((pred[y == k] == k).mean()) for k in range(len(labs)) if (y == k).any()}
            results[f"{task}/{name}"] = m
        if out_dir is not None:
            with open(Path(out_dir) / f"metrics_{task}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["protocol"] + list(METRICS) + ["n"])
                for name, _, _ in blocks:
                    m = results[f"{task}/{name}"]
                    w.writerow([name] + [f"{m[k]:.4f}" for k in METRICS] + [m["n"]])
            for name, _, _ in blocks:
                with open(Path(out_dir) / f"confusion_{task}_{name}.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["true\\pred"] + labs)
                    for lab, row_ in zip(labs, results[f"{task}/{name}"]["confusion"]):
                        w.writerow([lab] + row_)
        names = [b[0] for b in blocks]
        print(f"  {verbose_tag}{task:10s} n={len(y):5d}  bacc " + "  ".join(f"{n} {results[f'{task}/{n}']['bacc']:.4f}"
              for n in names) + "  | AUC " + "  ".join(f"{n} {results[f'{task}/{n}']['roc_auc']:.4f}" for n in names),
              flush=True)
    for name in {k.split("/", 1)[1] for k in results}:
        v = [m for k, m in results.items() if k.endswith("/" + name)]
        results[f"mean_{name}"] = float(np.mean([m["bacc"] for m in v]))
        results[f"mean_{name}_auc"] = float(np.nanmean([m["roc_auc"] for m in v]))
    return results


def flat_results(results, prefix):
    out = {}
    for k, v in results.items():
        if isinstance(v, dict):
            out[f"{prefix}{k.replace('/', '_')}"] = v["bacc"]
            out[f"{prefix}{k.replace('/', '_')}_auc"] = v["roc_auc"]
        else:
            out[f"{prefix}{k}"] = v
    return out


# ============================================================================ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--features-dir", default=None, help="fp16 .npy bags (stage_bags.py) or TRIDENT .h5; optional "
                                                        "when every slide is in --slide-feats")
    g.add_argument("--txt-feats", nargs="+", required=True,
                   help="tcga_reports_<model>.pt (extract_report_features.py); several files = several corpora "
                        "(slide-level tasks are evaluated on TCGA projects only)")
    g.add_argument("--train-all-extra", action="store_true",
                   help="every slide of the 2nd, 3rd... --txt-feats file is a training slide (no val/test split)")
    g.add_argument("--txt-extra-feats", nargs="*", default=[], help="extra text views (e.g. LLM rewrites): "
                                                                    "{slide_ids, features [N, D] or [N, V, D]}")
    g.add_argument("--val-frac", type=float, default=0.1)
    g.add_argument("--test-frac", type=float, default=0.1)
    g.add_argument("--max-train-slides", type=int, default=0, help="nested random subset of training slides (0 = all)")
    g.add_argument("--subset-seed", type=int, default=0)
    g.add_argument("--holdout-projects", default="", help="comma-separated TCGA projects removed from training and "
                                                          "from model selection (zero-shot to unseen classes)")
    g = p.add_argument_group("slide space")
    g.add_argument("--slide-embed", choices=["mean", "proto", "file"], default="mean")
    g.add_argument("--slide-feats", nargs="*", default=[], help="precomputed slide vectors (--save-slide-feats)")
    g.add_argument("--patch-logits-from", nargs="*", default=[],
                   help="--slide-feats files used ONLY for their Phase-1 patch logits (baseline / fusion columns), "
                        "e.g. the mean cache when the vectors come from a pretrained aggregator")
    g.add_argument("--save-slide-feats", default=None, help="write the slide vectors (+ prototypes, Phase-1 patch "
                                                            "logits) of TCGA and BRACS here")
    g.add_argument("--embed-max-patches", type=int, default=0, help="random patches per slide for the embedding "
                                                                    "(0 = all)")
    g.add_argument("--n-prototypes", type=int, default=1024)
    g.add_argument("--proto-sample", type=int, default=64, help="patches per training slide for the k-means")
    g.add_argument("--proto-iters", type=int, default=30)
    g.add_argument("--proto-tau", type=float, default=0.0, help="soft assignment temperature (0 = hard)")
    g = p.add_argument_group("text")
    g.add_argument("--text-source", choices=["report", "label"], default="report")
    g.add_argument("--txt-view", choices=["full", "sentmean", "all"], default="full")
    g.add_argument("--shuffle-labels", action="store_true", help="label mode: permute labels within each organ")
    g = p.add_argument_group("head")
    g.add_argument("--init-txt-from", default=None, help="Phase-1 train_projection checkpoint (project=text)")
    g.add_argument("--head", choices=["residual", "full", "fresh"], default=None,
                   help="default: residual for a patch-space slide embedding, fresh otherwise")
    g.add_argument("--adapter-rank", type=int, default=64)
    g.add_argument("--adapter-input", choices=["base", "text"], default="base")
    g.add_argument("--txt-depth", type=int, default=2)
    g.add_argument("--txt-width", type=int, default=1024)
    g.add_argument("--temperature", type=float, default=0.07, help="initial InfoNCE temperature")
    g.add_argument("--fixed-temperature", action="store_true")
    g = p.add_argument_group("loss / optimisation")
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--batch-organ", choices=["mixed", "same"], default="mixed")
    g.add_argument("--false-neg", choices=["none", "project", "text"], default="none")
    g.add_argument("--fn-quantile", type=float, default=0.99, help="--false-neg text: pairs above this quantile "
                                                                   "of report-report cosines are not negatives")
    g.add_argument("--pairs", default=None, help="Quilt pairs file (anchors and the selection guard)")
    g.add_argument("--quilt-weight", type=float, default=0.5)
    g.add_argument("--quilt-batch-size", type=int, default=1024)
    g.add_argument("--anchor-weight", type=float, default=0.0)
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--warmup-steps", type=int, default=0)
    g.add_argument("--grad-clip", type=float, default=0.0)
    g = p.add_argument_group("evaluation / selection")
    g.add_argument("--txt-model", default=None, help="local sentence-transformers folder (prompts)")
    g.add_argument("--test-feats", default=None)
    g.add_argument("--test-modes", default="resizecrop")
    add_zs_all_arg(p)
    g.add_argument("--arch-feats", nargs="*", default=[])
    g.add_argument("--slide-zs-ks", default="1,5,10,50,100", help="top-j poolings stored for the patch baseline")
    g.add_argument("--fusion-k", type=int, default=10, help="top-j of the patch baseline used in the fusion")
    g.add_argument("--fusion-alphas", default="0.5", help="comma-separated slide weights of the fusion")
    g.add_argument("--tasks", default=",".join(TCGA_TASKS))
    g.add_argument("--pancancer-min", type=int, default=10)
    g.add_argument("--eval-every", type=int, default=5)
    g.add_argument("--patch-eval", choices=["every", "end", "never"], default="every",
                   help="patch zero-shot / ARCH of the trained head (patch space only)")
    g.add_argument("--select", choices=["guarded", "slide_zs_val", "val_recall", "last"], default="guarded")
    g.add_argument("--select-metric", choices=["auc", "bacc"], default="auc")
    g.add_argument("--select-head", default="slide", help="slide, or fused<A> (e.g. fused0.5)")
    g.add_argument("--quilt-drop", type=float, default=0.02)
    g = p.add_argument_group("misc")
    g.add_argument("--num-workers", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--allow-cpu", action="store_true")
    g.add_argument("--runs-dir", default="runs_slide_sharelock")
    g.add_argument("--run-name", default=None)
    add_bracs_args(p)
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("no GPU visible to PyTorch; --allow-cpu to force")
    if args.slide_embed == "file" and not args.slide_feats:
        raise SystemExit("--slide-embed file needs --slide-feats")
    if args.slide_embed != "file" and not args.features_dir and not args.slide_feats:
        raise SystemExit("give --features-dir (patch bags) and/or --slide-feats")
    if args.text_source == "label" and not args.txt_model:
        raise SystemExit("--text-source label needs --txt-model (to encode the class prompts)")
    if args.select in ("guarded", "slide_zs_val") and not args.txt_model:
        print("no --txt-model: no slide zero-shot, selection falls back to val_recall")
        args.select = "val_recall"
    ks = tuple(int(k) for k in args.slide_zs_ks.split(","))
    if args.fusion_k not in ks:
        ks = tuple(sorted(set(ks) | {args.fusion_k}))
    fk = ks.index(args.fusion_k)
    alphas = [float(a) for a in args.fusion_alphas.split(",") if a.strip()]
    tcga_tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    holdout = {h.strip().upper().replace("TCGA-", "") for h in args.holdout_projects.split(",") if h.strip()}
    print(f"device: {device} ({torch.cuda.get_device_name() if device == 'cuda' else 'CPU'})", flush=True)
    run_dir = unique_dir(Path(args.runs_dir) / f"{args.run_name or 'slide_sharelock'}_{datetime.now():%m%d-%H%M}")
    print(f"run dir: {run_dir}", flush=True)

    # ------------------------------------------------------------ text + slide tables
    txt = load_text_tables(args.txt_feats)
    txt_model_name = txt["model"]
    pre_vec, pre_logits, pre_meta = load_slide_feats(args.slide_feats) if args.slide_feats else ({}, {}, {})
    for pth in args.patch_logits_from:
        d = torch.load(pth, map_location="cpu")
        n_ = 0
        for head_tag, (ids_, L_) in d.get("patch_logits", {}).items():
            for s_, l_ in zip(ids_, L_):
                pre_logits.setdefault(s_, {})[head_tag] = l_
                n_ += 1
        print(f"patch logits from {pth}: {n_:,} (slide, head) entries", flush=True)
    if args.slide_embed == "file" and pre_meta.get("embed"):
        print(f"slide space from file: {pre_meta['embed']}")
    have_files = set()
    if args.features_dir:
        for f in os.listdir(args.features_dir):
            if f.endswith(".npy") and not f.endswith(".part.npy"):
                have_files.add(f[:-4])
            elif f.endswith(".h5"):
                have_files.add(f[:-3])
    rows = [i for i, s in enumerate(txt["slide_ids"]) if s in pre_vec or (s in have_files and args.slide_embed != "file")]
    if not rows:
        raise SystemExit("no slide has both a report and a feature file / slide vector")
    sel = torch.tensor(rows, dtype=torch.long)
    slide_ids = [txt["slide_ids"][i] for i in rows]
    barcodes = [txt["barcodes"][i] for i in rows]
    projects = [txt["projects"][i] for i in rows]
    corpus = np.array([txt["corpus"][i] for i in rows])
    t_full = txt["full"][sel]
    t_sent = txt["sentmean"][sel] if txt["sentmean"] is not None else None
    N, txt_dim = len(rows), t_full.shape[1]
    split = np.array([split_of(b, args.val_frac, args.test_frac) for b in barcodes])
    if args.train_all_extra:
        split[corpus > 0] = "train"
    labels = np.array([label_of(pj) for pj in projects])
    organs = np.array([organ_of(pj) for pj in projects])
    del txt

    # ------------------------------------------------------------ Phase-1 head + prompt banks
    phase1, base_mlp_state, pcfg = None, None, None
    if args.init_txt_from:
        ck = torch.load(args.init_txt_from, map_location="cpu")
        pcfg = ck["model_cfg"]
        if pcfg.get("project") != "text" or pcfg["txt_dim"] != txt_dim:
            raise SystemExit(f"--init-txt-from must be a project=text checkpoint with txt_dim {txt_dim}")
        if ck.get("txt_model") and txt_model_name and ck["txt_model"] != txt_model_name:
            raise SystemExit(f"--init-txt-from was trained with {ck['txt_model']}, reports use {txt_model_name}")
        phase1 = ProjectionModel(**pcfg).to(device).eval()
        phase1.load_state_dict(ck["state_dict"])
        base_mlp_state = {k[len("txt_proj."):]: v for k, v in ck["state_dict"].items() if k.startswith("txt_proj.")}
    encoder = load_text_encoder(args.txt_model, device) if args.txt_model else None
    tcga_labels = sorted(PROJECT_CLASSES)
    bracs_tasks = bracs_tasks_of(args)
    bracs_classnames = {lab: syn for t in bracs_tasks for lab, syn in BRACS_CLASSES[t].items()}
    bracs_labels = list(bracs_classnames)
    bank_tcga = bank_bracs = None
    prompts_used = {}
    if encoder is not None:
        bank_tcga, pr = encode_class_bank(encoder, PROJECT_CLASSES, device)
        prompts_used.update(pr)
        bank_bracs, pr = encode_class_bank(encoder, bracs_classnames, device)
        prompts_used.update({f"bracs:{k}": v for k, v in pr.items()})
        (run_dir / "prompts.json").write_text(json.dumps(prompts_used, indent=1))
    heads_tcga, heads_bracs = [], []
    phase1_tag = Path(args.init_txt_from).parent.name + "/" + Path(args.init_txt_from).name if args.init_txt_from else None
    if phase1 is not None and encoder is not None:
        heads_tcga = [(phase1_tag, class_weights(phase1, bank_tcga, tcga_labels))]
        heads_bracs = [(phase1_tag, class_weights(phase1, bank_bracs, bracs_labels))]

    # ------------------------------------------------------------ slide embeddings (TCGA and other corpora)
    idx_split = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    centroids = pre_meta.get("centroids")
    if args.slide_embed == "proto" and centroids is None:
        if not args.features_dir:
            raise SystemExit("--slide-embed proto needs --features-dir (k-means on training patches)")
        reader = TCGABags(args.features_dir, {"slide_ids": slide_ids, "barcodes": barcodes, "projects": projects,
                                              "texts": [""] * N, "features": t_full}, "all")
        pos = {s: k for k, s in enumerate(reader.slide_ids)}
        tr = [pos[slide_ids[i]] for i in idx_split["train"] if slide_ids[i] in pos]
        t0 = time.time()
        dl = DataLoader(PatchSample(reader, tr, args.proto_sample, args.seed), batch_size=1,
                        num_workers=args.num_workers, collate_fn=lambda b: b[0])
        X = l2n(torch.cat([x for x in dl if len(x)]))
        print(f"k-means: {len(X):,} patches from {len(tr):,} training slides -> {args.n_prototypes} prototypes",
              flush=True)
        centroids = spherical_kmeans(X, args.n_prototypes, args.proto_iters, args.seed, device).cpu()
        del X
        torch.save({"centroids": centroids, "n_prototypes": args.n_prototypes}, run_dir / "prototypes.pt")
        print(f"  done in {time.time() - t0:.0f}s", flush=True)
    embedder = SlideEmbedder("proto" if args.slide_embed == "proto" else "mean",
                             centroids.to(device) if centroids is not None else None, args.proto_tau)
    embed_name = args.slide_embed if args.slide_embed != "file" else pre_meta.get("embed", "file")

    E = torch.zeros(N, 0)
    P_tcga = None
    use_pre = [i for i, s in enumerate(slide_ids) if s in pre_vec]
    compute = [i for i, s in enumerate(slide_ids) if s not in pre_vec]
    if args.slide_embed != "file" and use_pre and pre_meta.get("embed") not in (None, args.slide_embed):
        print(f"WARNING: --slide-feats holds '{pre_meta.get('embed')}' vectors, --slide-embed is '{args.slide_embed}': "
              f"those slides are recomputed from patches when possible")
        compute = [i for i in range(N) if slide_ids[i] in have_files or slide_ids[i] not in pre_vec]
        use_pre = [i for i in use_pre if i not in set(compute)]
    vecs, plog = {}, {}
    for i in use_pre:
        vecs[i] = pre_vec[slide_ids[i]]
        if phase1_tag and phase1_tag in pre_logits.get(slide_ids[i], {}):
            plog[i] = pre_logits[slide_ids[i]][phase1_tag]
    if compute:
        reader = TCGABags(args.features_dir, {"slide_ids": [slide_ids[i] for i in compute],
                                              "barcodes": [barcodes[i] for i in compute],
                                              "projects": [projects[i] for i in compute], "texts": [""] * len(compute),
                                              "features": t_full[torch.tensor(compute)]},
                          "all", max_patches=args.embed_max_patches or None)
        print(f"computing {embed_name} slide embeddings of {len(reader):,} slides from patches"
              + (f" (+ Phase-1 patch top-j logits)" if heads_tcga else ""), flush=True)
        master = {s: i for i, s in enumerate(slide_ids)}            # reader index -> master row (the reader
        r2m = [master[s] for s in reader.slide_ids]                   # drops slides without a feature file)
        dl = DataLoader(reader, batch_size=1, num_workers=args.num_workers, collate_fn=collate_bags)
        items = ((r2m[int(idx[0])], pt[0][m[0]]) for pt, m, _, idx in dl)
        keys, Ec, Pc = embed_items(items, embedder, device, heads_tcga, ks)
        for k, i in enumerate(keys):
            vecs[i] = Ec[k]
            if heads_tcga:
                plog[i] = Pc[phase1_tag][k]
    valid = np.array([i in vecs for i in range(N)])
    if not valid.any():
        raise SystemExit("no slide embedding could be computed")
    D = next(iter(vecs.values())).shape[0]
    E = torch.zeros(N, D)
    for i, v in vecs.items():
        E[i] = l2n(v)
    in_patch_space = embed_name == "mean" or pre_meta.get("space") == "patch"   # e.g. pretrain_slide_aggregator --arch pool
    patch_space = in_patch_space and phase1 is not None and D == pcfg["img_dim"]
    if heads_tcga:
        P_tcga = torch.full((N, len(ks), len(tcga_labels)), float("nan"))
        for i, l in plog.items():
            if l.shape == P_tcga.shape[1:]:
                P_tcga[i] = l.float()
    print(f"slides with a slide vector: {int(valid.sum()):,} of {N:,} (dim {D}, space '{embed_name}', "
          f"{'patch space' if patch_space else 'not the patch space'})", flush=True)

    # ------------------------------------------------------------ BRACS
    bracs = None
    if args.bracs_features_dir or args.bracs_labels or args.bracs_wsi_root:
        from bracs_wsi import BracsWSI, GROUPS, load_label_rows
        rows_b = load_label_rows(args.bracs_labels or None, None if args.bracs_labels else args.bracs_wsi_root)
        if args.bracs_split != "all":
            rows_b = [r for r in rows_b if r["split"] == args.bracs_split]
        bvec, blog = {}, {}
        for r in rows_b:
            if r["slide_id"] in pre_vec and (args.slide_embed == "file" or pre_meta.get("embed") == args.slide_embed):
                bvec[r["slide_id"]] = pre_vec[r["slide_id"]]
                if phase1_tag and phase1_tag + "|bracs" in pre_logits.get(r["slide_id"], {}):
                    blog[r["slide_id"]] = pre_logits[r["slide_id"]][phase1_tag + "|bracs"].float()
        todo = [r for r in rows_b if r["slide_id"] not in bvec]
        if todo and args.bracs_features_dir and args.slide_embed != "file":
            ds = BracsWSI(args.bracs_features_dir, labels=args.bracs_labels or None,
                          wsi_root=None if args.bracs_labels else args.bracs_wsi_root, split=args.bracs_split)
            need = {r["slide_id"] for r in todo}
            items = ((s, ds.get(s)) for s in ds.slide_ids if s in need)
            keys, Eb, Pb = embed_items(items, embedder, device, heads_bracs, ks)
            for k, s in enumerate(keys):
                bvec[s] = Eb[k]
                if heads_bracs:
                    blog[s] = Pb[phase1_tag][k]
        rows_b = [r for r in rows_b if r["slide_id"] in bvec]
        if rows_b:
            ids_b = [r["slide_id"] for r in rows_b]
            bracs = {"ids": ids_b, "sub": [r["label"] for r in rows_b], "E": torch.stack([l2n(bvec[s]) for s in ids_b]),
                     "P": torch.stack([blog[s] for s in ids_b]) if heads_bracs and all(s in blog for s in ids_b) else None}
            bracs["labels"] = {"7class": bracs["sub"], "3class": [GROUPS[s] for s in bracs["sub"]]}
            print(f"[bracs] {len(ids_b)} slides with a slide vector (split {args.bracs_split})", flush=True)
        else:
            print("[bracs] no slide vector available: BRACS skipped")

    # ------------------------------------------------------------ cache the slide vectors
    if args.save_slide_feats:
        ids_out = [slide_ids[i] for i in range(N) if valid[i]]
        feats = [E[i] for i in range(N) if valid[i]]
        logits_out = {}
        if P_tcga is not None:                                   # TCGA and BRACS logits have different class sets
            ok = [i for i in range(N) if valid[i] and torch.isfinite(P_tcga[i]).all()]
            if ok:
                logits_out[phase1_tag] = ([slide_ids[i] for i in ok], torch.stack([P_tcga[i] for i in ok]).half())
        if bracs is not None:
            ids_out += bracs["ids"]
            feats += list(bracs["E"])
        out = {"slide_ids": ids_out, "features": torch.stack(feats).half(),
               "meta": {"version": SLIDE_FEATS_VERSION, "embed": embed_name, "img_dim": D, "ks": list(ks),
                        "tcga_classes": tcga_labels, "features_dir": args.features_dir,
                        "embed_max_patches": args.embed_max_patches, "created": datetime.now().isoformat()},
               "patch_logits": logits_out}
        if bracs is not None and bracs["P"] is not None:
            out["patch_logits"][phase1_tag + "|bracs"] = (bracs["ids"], bracs["P"].half())
            out["meta"]["bracs_classes"] = bracs_labels
        if centroids is not None:
            out["centroids"] = centroids
        Path(args.save_slide_feats).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, args.save_slide_feats)
        mb = out["features"].numel() * 2 / 1e6
        print(f"slide vectors written to {args.save_slide_feats} ({len(ids_out):,} slides, {mb:.1f} MB of vectors)",
              flush=True)

    # ------------------------------------------------------------ pools
    keep_train = valid & ~np.isin(labels, list(holdout))
    if args.text_source == "label":
        keep_train &= np.isin(labels, tcga_labels)
    train_idx = np.array([i for i in idx_split["train"] if keep_train[i]], dtype=np.int64)
    if args.max_train_slides and args.max_train_slides < len(train_idx):
        perm = np.random.default_rng(args.subset_seed).permutation(np.sort(train_idx))
        train_idx = np.sort(perm[:args.max_train_slides])
    val_idx = np.array([i for i in idx_split["val"] if valid[i]], dtype=np.int64)
    test_idx = np.array([i for i in idx_split["test"] if valid[i]], dtype=np.int64)
    if len(train_idx) < args.batch_size:
        args.batch_size = max(2, len(train_idx))
        print(f"batch size reduced to {args.batch_size} (training slides)")
    print(f"slides  train {len(train_idx):,}  val {len(val_idx):,}  test {len(test_idx):,}"
          + (f"  | held out from training: {sorted(holdout)}" if holdout else "")
          + (f"  | corpora {np.bincount(corpus[train_idx]).tolist()}" if corpus.max() > 0 else ""), flush=True)

    # ------------------------------------------------------------ text views / label bank
    views = [t_full] + ([t_sent] if t_sent is not None and args.txt_view in ("sentmean", "all") else [])
    if args.txt_view == "sentmean":
        if t_sent is None:
            raise SystemExit("--txt-view sentmean: the report file has no features_sentmean")
        views = [t_sent]
    vmask = [torch.ones(N, dtype=torch.bool) for _ in views]
    if args.txt_view == "all" and args.txt_extra_feats:
        for x, m in load_extra_views(args.txt_extra_feats, slide_ids):
            views.append(x)
            vmask.append(m)
    V = torch.stack(views, 1).to(device)                     # [N, n_views, D_txt]
    VM = torch.stack(vmask, 1).to(device)
    lab_bank, lab_of = None, None
    if args.text_source == "label":
        lab = labels.copy()
        if args.shuffle_labels:
            rng = np.random.default_rng(args.seed + 7)
            for o in np.unique(organs[train_idx]):
                ii = train_idx[organs[train_idx] == o]
                lab[ii] = lab[rng.permutation(ii)]
        lab_bank = bank_tcga
        lab_of = lab
        print(f"ORACLE text: class prompts of the slide's project{' (labels shuffled within organ)' if args.shuffle_labels else ''}")

    def sample_text(b, rng):
        if lab_bank is not None:
            out = []
            for i in b:
                bank = lab_bank[lab_of[i]]
                out.append(bank[int(rng.integers(len(bank)))])
            return torch.stack(out)
        bt = torch.as_tensor(b, device=device)
        if V.shape[1] == 1:
            return V[bt, 0]
        w = VM[bt].float()
        pick = torch.multinomial(w / w.sum(1, keepdim=True), 1, generator=None).squeeze(1)
        return V[bt, pick]

    fn_frozen = l2n(t_full).to(device) if args.false_neg == "text" else None
    fn_thr = None
    if fn_frozen is not None:
        smp = torch.as_tensor(np.random.default_rng(0).choice(train_idx, min(4000, len(train_idx)), replace=False))
        c = fn_frozen[smp] @ fn_frozen[smp].t()
        c = c[~torch.eye(len(c), dtype=torch.bool, device=c.device)].float()
        c = c[torch.randperm(len(c), device=c.device)[:1_000_000]]          # torch.quantile has a size limit
        fn_thr = float(torch.quantile(c, args.fn_quantile))
        print(f"false negatives (text): report pairs with cos > {fn_thr:.4f} ({args.fn_quantile:.3f} quantile) are "
              f"not negatives")
    proj_code = torch.as_tensor(np.unique(labels, return_inverse=True)[1], device=device)

    def drop_mask(b):
        bt = torch.as_tensor(b, device=device)
        if args.false_neg == "project":
            return proj_code[bt][:, None] == proj_code[bt][None]
        if args.false_neg == "text":
            return (fn_frozen[bt] @ fn_frozen[bt].t()) > fn_thr
        return None

    # ------------------------------------------------------------ model
    head = args.head or ("residual" if patch_space else "fresh")
    if head in ("residual", "full") and not patch_space:
        raise SystemExit(f"--head {head} needs the slide space to be the Phase-1 patch space (--slide-embed mean + "
                         f"--init-txt-from); use --head fresh")
    base = None
    if head in ("residual", "full"):
        base = MLP(txt_dim, pcfg["img_dim"], depth=pcfg["depth"], width=pcfg["width"], norm=pcfg.get("norm", True),
                   dropout=pcfg.get("dropout", 0.0))
        base.load_state_dict(base_mlp_state)
    hcfg = dict(txt_dim=txt_dim, out_dim=D, head=head, rank=args.adapter_rank, adapter_input=args.adapter_input,
                depth=args.txt_depth, width=args.txt_width, init_temperature=args.temperature,
                learn_temperature=not args.fixed_temperature)
    model = SlideTextHead(base=base, **hcfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    f0 = phase1.txt_proj if phase1 is not None else None

    quilt = quilt_val = q_stream = None
    if args.pairs:
        quilt = QuiltPairs(args.pairs, device=device)
        if quilt.dims[1] != txt_dim:
            raise SystemExit(f"Quilt captions have dim {quilt.dims[1]}, reports {txt_dim}")
        if patch_space:
            quilt_val = quilt.retrieval_set("val") if len(quilt.images["val"]) else None
            if args.quilt_weight > 0 or args.anchor_weight > 0:
                q_stream = quilt_batches(quilt, min(args.quilt_batch_size, len(quilt.images["train"])))
        elif args.quilt_weight > 0 or args.anchor_weight > 0:
            print("note: Quilt anchors need a patch-space slide embedding; disabled")
    q_scale = float(phase1.scale()) if phase1 is not None else 1.0 / 0.07

    E_dev = E.to(device)
    organ_code = np.unique(organs, return_inverse=True)[1]
    steps_per_epoch = max(1, len(train_idx) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    config = {"args": vars(args), "head_cfg": hcfg, "n_trainable_params": n_params,
              "data": {"n": N, "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
                       "slide_embed": embed_name, "slide_dim": D, "patch_space": patch_space,
                       "txt_model": txt_model_name, "n_views": int(V.shape[1]), "holdout": sorted(holdout)},
              "env": {"torch": torch.__version__, "python": platform.python_version(),
                      "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "start": datetime.now().isoformat()}}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"head {head} ({n_params:,} trainable params)  batch {args.batch_size} ({args.batch_organ} organ)  "
          f"steps/epoch {steps_per_epoch}  lr {args.lr}  false-neg {args.false_neg}  quilt {args.quilt_weight if q_stream else 0}"
          f"  anchor {args.anchor_weight if q_stream else 0}", flush=True)

    # ------------------------------------------------------------ evaluation helpers
    modes = [m.strip() for m in args.test_modes.split(",") if m.strip()]
    state = {}

    def tcga_tasks_for(idx, exclude_holdout=False):
        idx = [i for i in idx if labels[i] in PROJECT_CLASSES and not (exclude_holdout and labels[i] in holdout)]
        if not idx:
            return {}
        y = labels[idx]
        col = {l: k for k, l in enumerate(tcga_labels)}
        out = {}
        for task, labs in build_tasks(y, args.pancancer_min, tcga_tasks).items():
            r = [i for i in idx if labels[i] in labs]
            out[task] = (labs, [labels[i] for i in r], r, [col[l] for l in labs])
        return out

    @torch.no_grad()
    def slide_zs(split_name, tag):
        if encoder is None:
            return {}
        idx = {"val": val_idx, "test": test_idx}[split_name]
        tasks = tcga_tasks_for(idx, exclude_holdout=split_name == "val")
        if not tasks:
            return {}
        model.eval()
        S = (E_dev @ class_weights(model, bank_tcga, tcga_labels)).cpu()
        P = None
        if P_tcga is not None:
            rows_ = [i for t in tasks.values() for i in t[2]]
            if torch.isfinite(P_tcga[rows_]).all():
                P = P_tcga[:, fk]
            elif "warned_p" not in state:
                print("  note: some evaluation slides have no Phase-1 patch logits: no patch baseline / fusion")
                state["warned_p"] = True
        d = run_dir / "slide_zs" / f"{split_name}_epoch{tag}"
        d.mkdir(parents=True, exist_ok=True)
        res = eval_tasks(tasks, S, P, float(model.scale()), q_scale, alphas, f"patch_top{args.fusion_k}", d,
                         f"tcga-{split_name} ")
        (d / "results.json").write_text(json.dumps(res, indent=2))
        return flat_results(res, f"slide_zs_{split_name}_")

    @torch.no_grad()
    def bracs_zs(tag):
        if bracs is None or encoder is None:
            return {}
        model.eval()
        S = (bracs["E"].to(device) @ class_weights(model, bank_bracs, bracs_labels)).cpu()
        P = bracs["P"][:, fk] if bracs["P"] is not None else None
        col = {l: k for k, l in enumerate(bracs_labels)}
        tasks = {t: (list(BRACS_CLASSES[t]), bracs["labels"][t], list(range(len(bracs["ids"]))),
                     [col[l] for l in BRACS_CLASSES[t]]) for t in bracs_tasks}
        d = run_dir / "bracs_zs" / f"epoch{tag}"
        d.mkdir(parents=True, exist_ok=True)
        res = eval_tasks(tasks, S, P, float(model.scale()), q_scale, alphas, f"patch_top{args.fusion_k}", d, "bracs ")
        (d / "results.json").write_text(json.dumps(res, indent=2))
        return {k: v for k, v in flat_results(res, "bracs_zs_").items() if not k.startswith("bracs_zs_mean")}

    @torch.no_grad()
    def val_retrieval():
        if len(val_idx) < 2:
            return {}
        model.eval()
        b = torch.as_tensor(val_idx, device=device)
        zt = model.encode_text(V[b, 0])
        out = recall_from_logits((zt @ E_dev[b].t()).cpu())
        out["val_loss"] = float(slide_nce(zt, E_dev[b], model.scale()))
        return {f"val_{k}" if not k.startswith("val_") else k: v for k, v in out.items()}

    @torch.no_grad()
    def patch_eval(tag):
        """Trained head in the patch space: how far the map moved (patch zero-shot, ARCH, Quilt retrieval)."""
        out = {}
        if not patch_space:
            return out
        model.eval()
        if quilt_val is not None:
            out.update({f"quilt_val_{k}": v for k, v in retrieval_metrics(model, *quilt_val).items()})
        full = args.patch_eval == "every" or (args.patch_eval == "end" and tag == "best")
        if full and encoder is not None and args.test_feats:
            d = run_dir / "zeroshot" / f"epoch{tag}"
            d.mkdir(parents=True, exist_ok=True)
            pr = {}
            out.update(zs_flat(zero_shot(model, encoder, args.test_feats, modes, device, d, pr, zs_all=args.zs_all)))
        if full and args.arch_feats:
            retr = arch_retrieval(model, args.arch_feats, txt_model_name, device)
            out.update({f"{n}_{k}": v for n, r in retr.items() for k, v in r.items() if "R@" in k})
        return out

    def evaluate_epoch(tag):
        return {**val_retrieval(), **patch_eval(tag), **slide_zs("val", tag), **bracs_zs(tag)}

    sel_key = f"slide_zs_val_mean_{args.select_head}" + ("_auc" if args.select_metric == "auc" else "")

    def score(row):
        if args.select == "val_recall":
            return row.get("val_mean_recall", -1.0)
        if args.select == "last":
            return 0.0
        s = row.get(sel_key, -1.0)
        if args.select == "guarded" and "quilt0" in state and "quilt_val_mean_recall" in row:
            if row["quilt_val_mean_recall"] < state["quilt0"] - args.quilt_drop:
                return -1e9
        return s

    def save(path, ep, metrics):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "head_cfg": hcfg,
                    "slide_embed": embed_name, "centroids": centroids, "epoch": ep, "val": metrics,
                    "txt_model": txt_model_name, "init_txt_from": args.init_txt_from,
                    "source": "train_slide_sharelock.py"}, path)
        if head == "full":                                       # plain MLP: train_projection format as well
            sd = {f"txt_proj.{k}": v.detach().cpu() for k, v in model.txt_proj.state_dict().items()}
            sd["logit_scale"] = model.logit_scale.detach().cpu().clone()
            torch.save({"state_dict": sd, "model_cfg": {**pcfg, "learn_temperature": True}, "epoch": ep, "val": metrics,
                        "txt_model": txt_model_name, "pairs": args.pairs, "source": "train_slide_sharelock.py"},
                       path.with_name(path.stem + "_projection.pt"))

    log_rows = []

    def write_log(row):
        log_rows.append(row)
        fields = []
        for r_ in log_rows:
            fields += [k for k in r_ if k not in fields]
        with open(run_dir / "train_log.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(log_rows)

    def summarise(prefix, row):
        names = [("val_mean_recall", "val R"), ("quilt_val_mean_recall", "quilt val R"), ("zs_mean", "patch zs"),
                 ("slide_zs_val_mean_slide", "TCGA-val slide bacc"), ("slide_zs_val_mean_slide_auc", "auc"),
                 (f"slide_zs_val_mean_patch_top{args.fusion_k}_auc", f"patch top{args.fusion_k} auc"),
                 ("bracs_zs_3class_slide_auc", "BRACS-3 slide auc"), ("bracs_zs_7class_slide_auc", "BRACS-7 slide auc")]
        return prefix + "  " + "  ".join(f"{n} {row[k]:.4f}" for k, n in names if k in row)

    # ------------------------------------------------------------ epoch 0 = initial model
    print("\nepoch 0 (initial model" + (": the Phase-1 text map on slide vectors, training-free" if head == "residual"
                                        else "") + "):", flush=True)
    row = {"epoch": 0, **evaluate_epoch(0)}
    if "quilt_val_mean_recall" in row:
        state["quilt0"] = row["quilt_val_mean_recall"]
    write_log(row)
    print(summarise("epoch   0", row), flush=True)
    best, best_epoch = score(row), 0
    save(run_dir / "model_best.pt", 0, row)

    # ------------------------------------------------------------ train
    step, t_start = 0, time.time()
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.batch_organ == "same":
            groups = [train_idx[organ_code[train_idx] == o] for o in np.unique(organ_code[train_idx])]
        else:
            groups = [train_idx]
        batches = []
        for gidx in groups:
            gidx = rng.permutation(gidx)
            batches += [gidx[s:s + args.batch_size] for s in range(0, len(gidx) - 1, args.batch_size)
                        if len(gidx[s:s + args.batch_size]) >= max(2, args.batch_size // 4)]
        batches = [batches[k] for k in rng.permutation(len(batches))]
        losses, qls, als, t_ep = [], [], [], time.time()
        for b in batches:
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step, total_steps, args.warmup_steps, args.lr)
            zt = model.encode_text(sample_text(b, rng))
            zv = E_dev[torch.as_tensor(b, device=device)]
            loss = slide_nce(zt, zv, model.scale(), drop_mask(b))
            total = loss
            l_q = l_a = torch.zeros((), device=device)
            if q_stream is not None:
                q_img, q_txt = next(q_stream)
                zq = model.encode_text(q_txt)
                if args.quilt_weight > 0:
                    l_q = clip_loss(l2n(q_img), zq, q_scale)
                    total = total + args.quilt_weight * l_q
                if args.anchor_weight > 0 and f0 is not None:
                    with torch.no_grad():
                        z0 = l2n(f0(q_txt))
                    l_a = (1 - (zq * z0).sum(-1)).mean()
                    total = total + args.anchor_weight * l_a
            opt.zero_grad(set_to_none=True)
            total.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss))
            qls.append(float(l_q))
            als.append(float(l_a))
            step += 1
        row = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else float("nan"),
               "loss_quilt": float(np.mean(qls)) if qls else 0.0, "loss_anchor": float(np.mean(als)) if als else 0.0,
               "temperature": model.temperature, "lr": opt.param_groups[0]["lr"], "epoch_s": round(time.time() - t_ep, 1)}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            row.update(evaluate_epoch(epoch))
            if args.select == "last" or score(row) > best:
                best, best_epoch = score(row), epoch
                save(run_dir / "model_best.pt", epoch, row)
            print(summarise(f"epoch {epoch:3d}  loss {row['loss']:.4f}  T {row['temperature']:.4f}", row), flush=True)
        else:
            print(f"epoch {epoch:3d}  loss {row['loss']:.4f}  quilt {row['loss_quilt']:.4f}  T {row['temperature']:.4f}",
                  flush=True)
        write_log(row)
    save(run_dir / "model_last.pt", args.epochs, row)

    # ------------------------------------------------------------ selected checkpoint: final evaluation
    ck = torch.load(run_dir / "model_best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    print(f"\nselected epoch {best_epoch} ({args.select}, {sel_key if args.select in ('guarded', 'slide_zs_val') else ''});"
          f" final evaluation on the TEST split:", flush=True)
    final = {**val_retrieval(), **patch_eval("best"), **slide_zs("test", "best"), **bracs_zs("best")}
    (run_dir / "results.json").write_text(json.dumps(
        {"selected_epoch": best_epoch, "select": args.select, "select_key": sel_key, "val": ck["val"],
         "final": final, "train_time_s": round(time.time() - t_start)}, indent=2, default=float))

    summary = {"run": run_dir.name, "slide_embed": embed_name, "head": head, "text_source": args.text_source,
               "shuffle_labels": args.shuffle_labels, "txt_view": args.txt_view, "batch_organ": args.batch_organ,
               "false_neg": args.false_neg, "quilt_weight": args.quilt_weight if q_stream else 0,
               "anchor_weight": args.anchor_weight if q_stream else 0, "n_train": len(train_idx),
               "holdout": ",".join(sorted(holdout)), "lr": args.lr, "epochs": args.epochs, "seed": args.seed,
               "select": args.select, "selected_epoch": best_epoch,
               "init_txt_from": Path(args.init_txt_from).parent.name if args.init_txt_from else "",
               **{k: round(v, 4) for k, v in final.items() if isinstance(v, float)}}
    first = [k for k in summary if not k.startswith(("zs_", "arch_", "slide_zs_", "bracs_zs_", "val_", "quilt_"))]
    slide_cols = sorted(k for k in summary if k.startswith(("slide_zs_", "bracs_zs_")))
    other = [k for k in summary if k.startswith(("val_", "quilt_"))]
    fields = first + other + slide_cols + (patch_summary_cols(args.zs_all) if patch_space else [])
    append_summary(Path(args.runs_dir) / "summary_slide_sharelock.csv", summary, fields)
    print(f"saved run to {run_dir}")


if __name__ == "__main__":
    main()
