#!/usr/bin/env python
"""
LIMIT-style training (Locked Image Multiple Instance pretraining; "Beyond Sparse Captions", NeurIPS 2026,
CONCH-Z) of a text projection on TCGA slide-report pairs, with frozen UNI2-h patch features, plus
patch-level zero-shot evaluation (BACH/CRC/MHIST/BreakHis) and ARCH retrieval every epoch.

What follows the paper (Eq. 1-4, Sec. 4):
  * image side frozen, nothing trainable on it; only the text side is trained (here: an MLP on frozen
    BioLORD report features, mapping into the UNI2-h space, like ShareLock project="text")
  * parameter-free report-conditioned attention over the raw patch embeddings:
        a_i(r) = softmax_i( v_i . r / tau_attn )            raw dot product, single head, tau_attn fixed
        h_W(r) = sum_i a_i(r) v_i
  * bags of K = N + 1 slide-report pairs from the SAME ORGAN (hard negatives; N = 4 by default)
  * every slide in the bag scored against every report of the bag: s_ij = cos(h_{W_i}(r_j), r_j) / tau_nce
  * similarity-weighted InfoNCE, slide -> report direction only, averaged over the K slides:
        L_i = -log( e^{s_ii} / (e^{s_ii} + sum_{j!=i} w_ij e^{s_ij}) ),   w_ij = 1 - (cos(r_i, r_j) + 1) / 2
    with NO gradient through w_ij; tau_nce = 0.07 fixed
  * AdamW, lr 1e-5, weight decay 1e-5, cosine annealing, short schedule (3 epochs), batch = 1 bag,
    best epoch on a held-out validation split
What differs (unavoidable here): text side is an MLP on frozen BioLORD features (paper: full CONCH v1.5
text tower), UNI2-h 256 px patches (paper: CONCH v1.5 448 px), ~6.5k TCGA PathText reports (paper: 335k
LLM-filtered clinical reports). Unspecified in the paper, chosen here: tau_attn (default 1.0, see the
attention diagnostics printed every --log-every steps), cosine similarity in s_ij, all patches per slide.
tau_attn must match the scale of the embeddings (raw dot product): with large-norm features (UNI2-h) a
small fixed value makes the initial attention lock onto random patches and the model memorises, a large
one gives near-uniform attention (= mean pooling, clearly worse in the paper's ablation). 'auto' searches
the tau_attn for which the initial attention spreads over --attn-target-eff (default 100) effective patches
per slide, matching the paper's finding that top-100 pooling performs like LIMIT. (A multiplier on the
pooled score std, used before, was miscalibrated on real slides: it mixes between-slide offsets into the
spread and ignores the number of patches; 13k-17k patches per TCGA slide.)

Ablation switches (paper Table 4 analogues): --negatives random, --no-weighting, --loss symmetric,
--attn-score cos.

Hospital-confounding switches (not in the paper; TCGA tissue source site = barcode characters 6-7):
  --negatives site      every bag from ONE organ AND ONE tissue source site: the hospital can no longer tell the
                        positive report from the negatives. (organ, site) groups with fewer than K training slides
                        are not used (the count is printed).
  --weight-space        what the negative weights w_ij = 1 - (cos(z_i, z_j) + 1) / 2 are computed from:
      model     (default, the paper) the trained report embedding r = MLP(t)
      frozen    the frozen report features t, centred on the training mean (control for 'residual')
      residual  the same, with the hospital directions projected out: within each organ, the (site mean - organ
                mean) vectors of the training reports (sites with >= --site-min slides, weighted by sqrt(n)) are
                stacked and their top singular directions (--site-energy of the energy, at most --site-rank-max)
                removed. The weights then follow report content, not hospital wording. A nearest-centroid probe
                (hospital within organ, and project within organ as a content check) is printed before / after.
  The training log also splits the mean negative weight into negatives with the same TCGA project as the positive
  (neg_weight_same_project: likely false negatives, should be low) and with another project (neg_weight_other_project).
  Every evaluation also reports, on the TCGA validation split, the share of top-1 report->slide retrieval errors
  whose retrieved slide comes from the TRUE slide's hospital (val_err_same_site), and the share expected if errors
  fell at random among the other slides of the same organ (val_err_same_site_chance). A ratio well above 1 means
  the model matches reports to slides partly by hospital.

Patch-level zero-shot and ARCH retrieval are evaluated before training (epoch 0 = the initial model,
e.g. the Quilt projection) and after every epoch; they are monitoring only. Model selection: with --pairs,
Quilt validation retrieval (--select quilt_val, the default then: held-out Quilt captions, measured with the
text MLP; Quilt is NOT trained on here); without --pairs, the TCGA validation split (--select val_recall);
or the last epoch -- never the benchmarks.
With --bracs-features-dir (+ --bracs-labels or --bracs-wsi-root), BRACS WSI zero-shot (3 / 7 classes, official
test split by default) is monitored the same way, with two protocols (eval_slide_zeroshot.py): CONCH's MI-Zero
top-j pooling on the text projection (bracs_zs_<task>_top<j>) and the paper's slide inference, class prompts as
attention queries with this run's tau_attn (bracs_zs_<task>_limit); outputs in bracs_zs/epoch<e>/.
With --c16-features-dir (+ --c16-labels), CAMELYON16 zero-shot (normal / tumor, all 399 slides by default;
tasks tumor / macro / micro) the same way: c16_zs_<task>_<pooling>[_auc], outputs in c16_zs/epoch<e>/.

Outputs in <runs-dir>/<run-name>_MMDD-HHMM/:
  config.json, train_log.csv (loss, val retrieval, zero-shot balanced accuracies, ARCH R@k per epoch),
  model_best.pt / model_last.pt (full model), model_best_projection.pt / model_last_projection.pt
  (train_projection format -> eval_projection.py), zeroshot/epoch<e>/ (confusion matrices, prompts),
  results.json; one row appended to <runs-dir>/summary_limit.csv.

Example (start from the patch-trained Quilt projection):
  python train_limit.py \
    --features-dir $SLURM_TMPDIR/bags --txt-feats .../tcga_reports_BioLORD-2023.pt \
    --init-txt-from .../runs/<quilt run>/model_best.pt \
    --test-feats .../features/uni2h --txt-model .../weights/BioLORD-2023 \
    --arch-feats .../arch_pubmed.pt .../arch_books.pt \
    --runs-dir .../runs_limit --run-name limit_quiltinit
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
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

import pathlib, sys  # noqa: E401  (shared modules live in ../utils)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "utils"))

from projection import MLP, ProjectionModel
from tcga_bags import TCGABags, collate_bags
from train_projection import SUMMARY_COLS, add_zs_all_arg, append_summary, patch_summary_cols, zs_flat, arch_retrieval, load_text_encoder, retrieval_metrics, zero_shot
from quilt_pairs import QuiltPairs
from train_slide_text import evaluate, unique_dir
from eval_slide_zeroshot import (WSI_PREFIXES, add_wsi_args, load_wsi_cohorts, wsi_by_cohort, wsi_requested,
                                 wsi_summary_columns, wsi_zero_shot)

# TCGA project -> organ (several projects share an organ: those are the hardest negatives)
TCGA_ORGAN = {
    "ACC": "adrenal", "PCPG": "adrenal", "BLCA": "bladder", "BRCA": "breast", "CESC": "cervix",
    "CHOL": "bile_duct", "COAD": "colorectal", "READ": "colorectal", "DLBC": "lymph_node",
    "ESCA": "esophagus", "GBM": "brain", "LGG": "brain", "HNSC": "head_neck", "KICH": "kidney",
    "KIRC": "kidney", "KIRP": "kidney", "LIHC": "liver", "LUAD": "lung", "LUSC": "lung",
    "MESO": "pleura", "OV": "ovary", "PAAD": "pancreas", "PRAD": "prostate", "SARC": "soft_tissue",
    "SKCM": "skin", "STAD": "stomach", "TGCT": "testis", "THCA": "thyroid", "THYM": "thymus",
    "UCEC": "uterus", "UCS": "uterus", "UVM": "eye",
}


def organ_of(project):
    p = str(project).replace("TCGA-", "").upper()
    return TCGA_ORGAN.get(p, p or "unknown")


# ----------------------------------------------------------------------------- data
class BagSampler(Sampler):
    """Yields, per step, the indices of `bags_per_step` bags of exactly K slides.
    negatives="organ": every bag from one organ (LIMIT); "site": from one (organ, site) group (groups prebuilt by
    the caller); "random": bags drawn across all organs.
    Each epoch reshuffles; slides left over (organ size not a multiple of K) differ from epoch to epoch."""

    def __init__(self, groups, k, bags_per_step=1, negatives="organ", seed=0):
        self.k, self.bps, self.negatives, self.seed, self.epoch = k, bags_per_step, negatives, seed, 0
        grouped = negatives in ("organ", "site")
        self.groups = {g: idx for g, idx in groups.items() if len(idx) >= k} if grouped else \
            {"all": [i for idx in groups.values() for i in idx]}
        self.skipped = {g: len(idx) for g, idx in groups.items() if grouped and len(idx) < k}

    def _bags(self):
        rng = random.Random(self.seed + self.epoch)
        bags = []
        for idx in self.groups.values():
            idx = idx[:]
            rng.shuffle(idx)
            bags += [idx[s:s + self.k] for s in range(0, len(idx) - self.k + 1, self.k)]
        rng.shuffle(bags)
        return bags

    def __iter__(self):
        bags = self._bags()
        self.epoch += 1
        for s in range(0, len(bags) - self.bps + 1, self.bps):
            yield [i for b in bags[s:s + self.bps] for i in b]

    def __len__(self):
        return sum(len(idx) // self.k for idx in self.groups.values()) // self.bps


# ----------------------------------------------------------------------------- model
class LimitModel(nn.Module):
    def __init__(self, img_dim, txt_dim, txt_depth=2, txt_width=1024, txt_norm=True, txt_dropout=0.0,
                 attn_temperature=1.0, nce_temperature=0.07, attn_score="dot"):
        super().__init__()
        self.txt_proj = MLP(txt_dim, img_dim, depth=txt_depth, width=txt_width, norm=txt_norm, dropout=txt_dropout)
        self.attn_temperature, self.nce_temperature, self.attn_score = attn_temperature, nce_temperature, attn_score

    @property
    def temperature(self):
        return self.nce_temperature

    def encode_text(self, txt):
        """r = text embedding in the patch space (unnormalised: the attention uses the raw dot product)."""
        return self.txt_proj(txt)

    def _scores(self, r, v):
        if self.attn_score == "cos":
            r, v = F.normalize(r, dim=-1), F.normalize(v, dim=-1)
        elif self.attn_score == "unitq":          # unit-norm report, raw patches: tau_attn alone sets the sharpness
            r = F.normalize(r, dim=-1)
        return r, v

    def attention(self, r, patches, mask):
        """r [T, D], patches [S, N, D], mask [S, N] -> attention [T, S, N] (softmax over each slide's patches)."""
        if not torch.is_autocast_enabled(patches.device.type):
            patches = patches.to(r.dtype)
        q, k = self._scores(r, patches)
        a = torch.einsum("td,snd->tsn", q, k.to(q.dtype)) / self.attn_temperature
        a = a.masked_fill(~mask[None], float("-inf"))
        return a.float().softmax(-1)

    def slide_embeddings(self, r, patches, mask):
        """Normalised report-conditioned slide embeddings h_W(r) [T, S, D] (same API as SlideTextModel)."""
        a = self.attention(r, patches, mask)
        if not torch.is_autocast_enabled(patches.device.type):
            patches = patches.to(a.dtype)
        h = torch.einsum("tsn,snd->tsd", a.to(patches.dtype), patches)
        return F.normalize(h.float(), dim=-1)

    def bag_logits(self, r, patches, mask):
        """r [B, K, D], patches [B, K, N, D], mask [B, K, N] -> s [B, K_slide, K_report] = cos(h_{W_i}(r_j), r_j) / tau."""
        if not torch.is_autocast_enabled(patches.device.type):
            patches = patches.to(r.dtype)
        q, k = self._scores(r, patches)
        a = torch.einsum("bjd,bind->bjin", q, k.to(q.dtype)) / self.attn_temperature        # [B, report, slide, N]
        a = a.masked_fill(~mask[:, None], float("-inf")).float().softmax(-1)
        h = torch.einsum("bjin,bind->bijd", a.to(patches.dtype), patches)                  # [B, slide, report, D]
        return torch.einsum("bijd,bjd->bij", F.normalize(h.float(), dim=-1),
                            F.normalize(r.float(), dim=-1)) / self.nce_temperature, a

    def projection_checkpoint(self, img_dim, txt_dim, cfg):
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items() if k.startswith("txt_proj.")}
        sd["logit_scale"] = torch.tensor(math.log(1.0 / self.nce_temperature))
        pcfg = dict(img_dim=img_dim, txt_dim=txt_dim, project="text", embed_dim=None, depth=cfg["txt_depth"],
                    width=cfg["txt_width"], norm=cfg["txt_norm"], dropout=cfg["txt_dropout"],
                    init_temperature=self.nce_temperature, learn_temperature=True)
        return sd, pcfg


def limit_loss(s, r, weighting=True, direction="slide2report"):
    """s [B, K, K] (slide i, report j), r [B, K, D] the embeddings the negative weights are computed from (the
    trained report embedding in the paper; see --weight-space). Weighted InfoNCE (Eq. 3-4)."""
    B, K, _ = s.shape
    target = torch.arange(K, device=s.device).repeat(B)
    eye = torch.eye(K, dtype=torch.bool, device=s.device)
    logits = s
    if weighting:
        with torch.no_grad():                                                   # no gradient through w_ij
            z = F.normalize(r.float(), dim=-1)
            w = 1.0 - (z @ z.transpose(1, 2) + 1.0) / 2.0                      # [B, K, K]
            logw = torch.log(w.clamp_min(1e-8)).masked_fill(eye, 0.0)          # positive term unweighted
        logits = s + logw                                                       # w e^s = e^(s + log w)
    loss = F.cross_entropy(logits.reshape(B * K, K), target)
    if direction == "symmetric":
        lt = s.transpose(1, 2) + (logw.transpose(1, 2) if weighting else 0)
        loss = 0.5 * (loss + F.cross_entropy(lt.reshape(B * K, K), target))
    return loss


# ----------------------------------------------------------------------------- utils
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    return base_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def negative_weights(r):
    """Mean / min of the LIMIT negative weights w_ij = 1 - (cos(r_i, r_j) + 1) / 2 over the off-diagonal pairs."""
    z = F.normalize(r.float(), dim=-1)
    w = 1.0 - (z @ z.transpose(1, 2) + 1.0) / 2.0
    off = w[:, ~torch.eye(w.shape[1], dtype=torch.bool, device=w.device)]
    return float(off.mean()), float(off.min())


def site_of(barcode):
    """TCGA tissue source site: barcode characters 6-7 (TCGA-XX-....)."""
    return barcode[5:7] if str(barcode).startswith("TCGA-") else "unk"


def hospital_directions(X, organs, sites, min_n=5, energy=0.9, rank_max=128):
    """X [n, D] frozen report features (training split). Within each organ, the (site mean - organ mean) vectors of
    sites with >= min_n slides, weighted by sqrt(n), are stacked; their top right-singular vectors (enough for
    `energy` of the energy, at most rank_max) span the hospital directions. Returns (V [D, r], info)."""
    X = np.asarray(X, dtype=np.float64)
    rows, n_groups = [], 0
    for o in sorted(set(organs)):
        io = np.flatnonzero(np.asarray(organs) == o)
        mu = X[io].mean(0)
        for st in sorted(set(np.asarray(sites)[io])):
            ig = io[np.asarray(sites)[io] == st]
            if len(ig) >= min_n:
                rows.append(np.sqrt(len(ig)) * (X[ig].mean(0) - mu))
                n_groups += 1
    if not rows:
        return np.zeros((X.shape[1], 0)), {"groups": 0, "rank": 0}
    M = np.stack(rows)
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    cum = np.cumsum(S ** 2) / np.sum(S ** 2)
    r = int(min(rank_max, np.searchsorted(cum, energy) + 1, len(S)))
    return Vt[:r].T, {"groups": n_groups, "rank": r, "energy": float(cum[r - 1])}


def centroid_probe(Xtr, ytr, gtr, Xva, yva, gva, min_n=5):
    """Nearest-centroid classification of y within each group g (e.g. site within organ), cosine on centred
    features; balanced accuracy pooled over groups, and its chance level (mean of 1 / n_classes)."""
    from collections import Counter
    correct, total, chance = defaultdict(int), defaultdict(int), []
    Xtr, Xva = np.asarray(Xtr, dtype=np.float64), np.asarray(Xva, dtype=np.float64)
    for g in sorted(set(gtr)):
        itr = [i for i, x in enumerate(gtr) if x == g]
        cnt = Counter(ytr[i] for i in itr)
        classes = sorted(c for c, n in cnt.items() if n >= min_n)
        iva = [i for i, x in enumerate(gva) if x == g and yva[i] in classes]
        if len(classes) < 2 or not iva:
            continue
        C = np.stack([Xtr[[i for i in itr if ytr[i] == c]].mean(0) for c in classes])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
        Z = Xva[iva] / (np.linalg.norm(Xva[iva], axis=1, keepdims=True) + 1e-12)
        pred = np.asarray(classes)[np.argmax(Z @ C.T, 1)]
        for i, pr in zip(iva, pred):
            total[(g, yva[i])] += 1
            correct[(g, yva[i])] += int(pr == yva[i])
        chance.append(1.0 / len(classes))
    if not total:
        return float("nan"), float("nan")
    return float(np.mean([correct[k] / total[k] for k in total])), float(np.mean(chance))


def same_site_errors(logits, sites, organs):
    """Top-1 report->slide retrieval errors whose retrieved slide shares the true slide's site, and the share expected
    if errors fell uniformly on the other slides of the same organ."""
    pred = logits.argmax(1).numpy()
    sites, organs = np.asarray(sites), np.asarray(organs)
    err = np.flatnonzero(pred != np.arange(len(pred)))
    if len(err) == 0:
        return {}
    same = float(np.mean(sites[pred[err]] == sites[err]))
    exp = []
    for i in err:
        pool = np.flatnonzero((organs == organs[i]) & (np.arange(len(organs)) != i))
        if len(pool):
            exp.append(float(np.mean(sites[pool] == sites[i])))
    same_organ = float(np.mean(organs[pred[err]] == organs[err]))
    return {"err_same_site": same, "err_same_site_chance": float(np.mean(exp)) if exp else float("nan"),
            "err_same_organ": same_organ, "n_err": int(len(err))}


@torch.no_grad()
def weights_by_project(z, proj_codes):
    """Mean LIMIT negative weight for negatives with the SAME TCGA project as the positive and with a DIFFERENT one
    (z [B, K, D] the weight embeddings, proj_codes [B, K] ints); nan when a bag has no such pair."""
    zz = F.normalize(z.float(), dim=-1)
    w = 1.0 - (zz @ zz.transpose(1, 2) + 1.0) / 2.0
    off = ~torch.eye(w.shape[1], dtype=torch.bool, device=w.device)
    same = (proj_codes[:, :, None] == proj_codes[:, None, :]) & off
    diff = (proj_codes[:, :, None] != proj_codes[:, None, :]) & off
    f = lambda m: float(w[m].mean()) if m.any() else float("nan")
    return f(same), f(diff)


@torch.no_grad()
def attention_stats(a, mask):
    """a [B, report, slide, N] -> effective number of patches (exp entropy) and top-1 weight, own slide."""
    K = a.shape[1]
    own = a[:, torch.arange(K), torch.arange(K)]                                    # [B, K, N]
    m = mask.float()
    ent = -(own.clamp_min(1e-12).log() * own * m).sum(-1)
    return float(ent.mean().exp()), float(own.max(-1).values.mean()), float(m.sum(-1).mean())   # geometric mean


@torch.no_grad()
def calibration_scores(model, dl, K, device, n_batches=8):
    """Raw report.patch scores of the initial model, one vector per (report, own slide) pair (real patches only)."""
    out = []
    for b, (patches, mask, txt, _) in enumerate(dl):
        B = patches.shape[0] // K
        patches = patches.to(device).view(B, K, *patches.shape[1:])
        mask = mask.to(device).view(B, K, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):   # same precision as training
            if device != "cuda":
                patches = patches.float()
            r = model.encode_text(txt.to(device).view(B, K, -1).float())
            q, k = model._scores(r, patches)
            sc = torch.einsum("bkd,bknd->bkn", q, k.to(q.dtype)).float()
        out += [sc[i, j][mask[i, j]] for i in range(B) for j in range(K)]
        if b + 1 >= n_batches:
            break
    return out


def effective_patches(scores, tau, summary=False):
    """Geometric mean over (report, slide) pairs of exp(entropy(softmax(scores / tau))), the effective number of
    attended patches. Geometric, not arithmetic: the per-slide counts are very skewed (a few near-uniform slides
    would otherwise dominate, e.g. mean 100 while the median slide attends to 1-4 patches)."""
    eff = []
    for sc in scores:
        a = (sc.float() / tau).softmax(-1)
        eff.append(torch.exp(-(a * a.clamp_min(1e-30).log()).sum()))
    eff = torch.stack(eff)
    g = float(eff.log().mean().exp())
    if summary:
        return g, float(eff.min()), float(eff.median()), float(eff.max())
    return g


def tau_for_target(scores, target, iters=60):
    """Bisection (in log tau) for the tau_attn giving `target` effective patches (geometric mean over slides)."""
    within = float(torch.stack([sc.std() for sc in scores]).mean())          # within-slide spread
    lo, hi = math.log(within * 1e-3), math.log(within * 1e3)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if effective_patches(scores, math.exp(mid)) > target:
            hi = mid                                                          # too soft -> smaller tau
        else:
            lo = mid
    return math.exp(0.5 * (lo + hi)), within


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--features-dir", required=True, help="fp16 .npy bags (stage_bags.py) or TRIDENT .h5")
    p.add_argument("--txt-feats", required=True, help="tcga_reports_<model>.pt (extract_report_features.py)")
    p.add_argument("--txt-view", choices=["full", "sentmean"], default="full")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--max-patches", type=int, default=0, help="random patches per slide (0 = all, as in LIMIT)")
    # bags / loss (LIMIT defaults)
    p.add_argument("--n-negatives", type=int, default=4, help="N negatives per bag, K = N + 1 (paper Sec. 4.5: 4)")
    p.add_argument("--bags-per-step", type=int, default=1, help="bags per optimisation step (paper: batch size 1)")
    p.add_argument("--negatives", choices=["organ", "site", "random"], default="organ",
                   help="same-organ (LIMIT), same organ AND same tissue source site, or random bags")
    p.add_argument("--weight-space", choices=["model", "frozen", "residual"], default="model",
                   help="negative weights from the trained report embedding (paper), the centred frozen report "
                        "features, or the same with the hospital directions removed (see the docstring)")
    p.add_argument("--site-min", type=int, default=5, help="residual: min training slides for a site to define a direction")
    p.add_argument("--site-energy", type=float, default=0.9, help="residual: share of the between-site energy removed")
    p.add_argument("--site-rank-max", type=int, default=128, help="residual: at most this many directions removed")
    p.add_argument("--no-weighting", action="store_true", help="plain InfoNCE (ablation)")
    p.add_argument("--loss", choices=["slide2report", "symmetric"], default="slide2report")
    p.add_argument("--attn-temperature", default="auto",
                   help="tau_attn, fixed during training (value not given in the paper). 'auto' (default): chosen "
                        "on a few training bags before training, see --attn-target-eff; or a number")
    p.add_argument("--attn-target-eff", type=float, default=100.0,
                   help="auto: tau_attn such that the initial attention spreads over this many effective patches "
                        "(exp of the entropy; geometric mean over the calibration slides). Default 100: in the paper, "
                        "top-100 pooling matches LIMIT (66.7 vs 66.6). 0 = use --attn-auto-scale instead")
    p.add_argument("--attn-auto-scale", type=float, default=1.0,
                   help="only with --attn-target-eff 0: tau_attn = this x the mean within-slide std of the scores")
    p.add_argument("--nce-temperature", type=float, default=0.07)
    p.add_argument("--attn-score", choices=["dot", "unitq", "cos"], default="dot",
                   help="dot = raw v.r (paper); unitq = unit-norm r . raw v (the MLP cannot sharpen the attention "
                        "by growing its output norm); cos = both normalised")
    # text model
    p.add_argument("--init-txt-from", default=None,
                   help="train_projection-format checkpoint (project=text), e.g. Quilt model_best.pt; its "
                        "depth/width/norm override the --txt-* flags")
    p.add_argument("--txt-depth", type=int, default=2)
    p.add_argument("--txt-width", type=int, default=1024)
    p.add_argument("--no-txt-norm", action="store_true")
    p.add_argument("--txt-dropout", type=float, default=0.0)
    # optimisation (LIMIT defaults)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--grad-clip", type=float, default=0.0, help="0 = off (not in the paper)")
    p.add_argument("--select", choices=["quilt_val", "val_recall", "last"], default=None,
                   help="quilt_val = Quilt validation retrieval (needs --pairs; default when --pairs is given), "
                        "val_recall = TCGA validation retrieval (default without --pairs), last")
    p.add_argument("--pairs", default=None,
                   help="Quilt pairs file: its validation split is used for model selection (not for training)")
    # patch-level monitoring
    p.add_argument("--test-feats", default=None, help="--out-dir of extract_uni2h_test_data.py (zero-shot each epoch)")
    p.add_argument("--txt-model", default=None, help="local sentence-transformers folder (needed with --test-feats)")
    p.add_argument("--test-modes", default="resizecrop", help="resizecrop = standard protocol (reported)")
    add_zs_all_arg(p)
    p.add_argument("--arch-feats", nargs="*", default=[])
    p.add_argument("--no-eval-epoch0", action="store_true", help="skip the evaluation of the initial model")
    # misc
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--runs-dir", default="runs_limit")
    p.add_argument("--run-name", default=None)
    add_wsi_args(p)
    p.add_argument("--slide-zs-ks", default="1,5,10,50,100", help="BRACS / CAMELYON16 zero-shot top-j pooling (CONCH protocol)")
    args = p.parse_args()
    if wsi_requested(args) and not args.txt_model:
        raise SystemExit("--bracs-features-dir / --c16-features-dir need --txt-model (to encode the zero-shot prompts)")
    if args.test_feats and not args.txt_model:
        raise SystemExit("--test-feats needs --txt-model (to encode the zero-shot prompts)")

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("no GPU visible to PyTorch; --allow-cpu to force")
    print(f"device: {device} ({torch.cuda.get_device_name() if device == 'cuda' else 'CPU'})", flush=True)
    name = args.run_name or "limit"
    run_dir = unique_dir(Path(args.runs_dir) / f"{name}_{datetime.now():%m%d-%H%M}")
    print(f"run dir: {run_dir}", flush=True)

    # ------------------------------------------------------------ data
    txt_all = torch.load(args.txt_feats, map_location="cpu")
    kw = dict(txt_view=args.txt_view, val_frac=args.val_frac, test_frac=args.test_frac)
    train = TCGABags(args.features_dir, txt_all, "train", max_patches=args.max_patches or None, **kw)
    val = TCGABags(args.features_dir, txt_all, "val", **kw)
    test = TCGABags(args.features_dir, txt_all, "test", **kw)
    del txt_all
    img_dim, txt_dim = train.img_dim, train.txt_dim
    tr_organs = [organ_of(p_) for p_ in train.projects]
    tr_sites = [site_of(b) for b in train.barcodes]
    groups = defaultdict(list)
    for i, o in enumerate(tr_organs):
        groups[f"{o}|{tr_sites[i]}" if args.negatives == "site" else o].append(i)
    K = args.n_negatives + 1
    sampler = BagSampler(groups, K, args.bags_per_step, args.negatives, args.seed)
    if sampler.skipped:
        n_skip = sum(sampler.skipped.values())
        what = "(organ, site) groups" if args.negatives == "site" else "organs"
        print(f"{what} with fewer than K={K} training slides (not used): {len(sampler.skipped)} groups, "
              f"{n_skip:,} slides ({100 * n_skip / max(1, len(train)):.1f}% of training)"
              + ("" if args.negatives == "site" else f": {sampler.skipped}"), flush=True)
    if args.negatives == "site":
        print(f"site bags: {len(sampler.groups)} (organ, site) groups with >= {K} training slides, "
              f"{sum(len(v) for v in sampler.groups.values()):,} slides usable", flush=True)

    # negative-weight space
    W_mean = W_proj = None
    site_info = {}
    if args.weight_space != "model" and not args.no_weighting:
        Xtr = train.txt.numpy()
        W_mean = torch.tensor(Xtr.mean(0), dtype=torch.float32)
        if args.weight_space == "residual":
            V, site_info = hospital_directions(Xtr - Xtr.mean(0), tr_organs, tr_sites, args.site_min,
                                               args.site_energy, args.site_rank_max)
            W_proj = torch.eye(Xtr.shape[1]) - torch.tensor(V @ V.T, dtype=torch.float32)
            print(f"hospital directions: {site_info['rank']} removed (of {Xtr.shape[1]}), from {site_info['groups']} "
                  f"(organ, site) groups, {site_info.get('energy', 0):.2f} of the between-site energy", flush=True)
        va_organs = [organ_of(p_) for p_ in val.projects]
        va_sites = [site_of(b) for b in val.barcodes]
        Xva = val.txt.numpy()

        def tf(X):
            Z = torch.tensor(X, dtype=torch.float32) - W_mean
            return (Z @ W_proj if W_proj is not None else Z).numpy()

        tr_proj = [str(p_).replace("TCGA-", "") for p_ in train.projects]
        va_proj = [str(p_).replace("TCGA-", "") for p_ in val.projects]
        for label, X1, X2 in (("centred frozen", Xtr - Xtr.mean(0), Xva - Xtr.mean(0)),
                              *((("hospital removed", tf(Xtr), tf(Xva)),) if W_proj is not None else ())):
            hs, hc = centroid_probe(X1, tr_sites, tr_organs, X2, va_sites, va_organs, args.site_min)
            ps, pc = centroid_probe(X1, tr_proj, tr_organs, X2, va_proj, va_organs, args.site_min)
            site_info[f"probe_site_{label.split()[0]}"], site_info[f"probe_project_{label.split()[0]}"] = hs, ps
            print(f"  nearest-centroid probe on validation reports ({label}): hospital within organ {hs:.3f} "
                  f"(chance {hc:.3f})  |  project within organ {ps:.3f} (chance {pc:.3f})", flush=True)
        W_mean = W_mean.to(device)
        W_proj = W_proj.to(device) if W_proj is not None else None
    va_sites_all = [site_of(b) for b in val.barcodes]
    va_organs_all = [organ_of(p_) for p_ in val.projects]

    proj_index = {p_: k for k, p_ in enumerate(sorted(set(train.projects)))}
    tr_proj_code = torch.tensor([proj_index[p_] for p_ in train.projects])

    def weight_inputs(r, txt):
        """Embeddings the negative weights are computed from (see --weight-space)."""
        if args.weight_space == "model" or W_mean is None:
            return r
        z = txt.float() - W_mean
        return z @ W_proj if W_proj is not None else z
    print(f"slides  train {len(train):,}  val {len(val):,}  test {len(test):,}  |  organs "
          f"{len(groups)}  ({', '.join(f'{g} {len(v)}' for g, v in sorted(groups.items(), key=lambda x: -len(x[1])))})",
          flush=True)
    dl = DataLoader(train, batch_sampler=sampler, collate_fn=collate_bags, num_workers=args.num_workers,
                    pin_memory=True, persistent_workers=args.num_workers > 0,
                    prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None)

    # ------------------------------------------------------------ model
    auto_tau = str(args.attn_temperature).lower() == "auto"
    cfg = dict(img_dim=img_dim, txt_dim=txt_dim, txt_depth=args.txt_depth, txt_width=args.txt_width,
               txt_norm=not args.no_txt_norm, txt_dropout=args.txt_dropout,
               attn_temperature=1.0 if auto_tau else float(args.attn_temperature),
               nce_temperature=args.nce_temperature,
               attn_score=args.attn_score)
    init = None
    if args.init_txt_from:
        init = torch.load(args.init_txt_from, map_location="cpu")
        c = init["model_cfg"]
        if c.get("project") != "text" or (c["img_dim"], c["txt_dim"]) != (img_dim, txt_dim):
            raise SystemExit(f"--init-txt-from must be a project=text checkpoint with dims {img_dim}/{txt_dim}")
        if init.get("txt_model") and train.txt_model and init["txt_model"] != train.txt_model:
            raise SystemExit(f"--init-txt-from was trained with {init['txt_model']}, reports use {train.txt_model}")
        cfg.update(txt_depth=c["depth"], txt_width=c["width"], txt_norm=c.get("norm", True),
                   txt_dropout=c.get("dropout", 0.0))
    model = LimitModel(**cfg).to(device)
    if init is not None:
        model.load_state_dict({k: v for k, v in init["state_dict"].items() if k.startswith("txt_proj.")})
        print(f"text MLP initialised from {args.init_txt_from} (depth {cfg['txt_depth']}, width {cfg['txt_width']})")
    if auto_tau:
        model.eval()
        with torch.no_grad():
            cal = calibration_scores(model, dl, K, device)
            n_mean = float(np.mean([len(c) for c in cal]))
            if args.attn_target_eff > 0:
                tau, within = tau_for_target(cal, args.attn_target_eff)
                how = f"target {args.attn_target_eff:.0f} effective patches"
            else:
                within = float(torch.stack([c.std() for c in cal]).mean())
                tau, how = within * args.attn_auto_scale, f"{args.attn_auto_scale} x within-slide std"
            g, lo_, med_, hi_ = effective_patches(cal, tau, summary=True)
        cfg["attn_temperature"] = model.attn_temperature = tau
        print(f"tau_attn auto ({how}): within-slide score std {within:.3f} -> tau_attn {tau:.4f}\n"
              f"  initial attention on {len(cal)} calibration slides ({n_mean:.0f} patches on average): effective "
              f"patches geometric mean {g:.0f}, min {lo_:.0f}, median {med_:.0f}, max {hi_:.0f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(sampler)
    total = steps_per_epoch * args.epochs
    n_params = sum(q.numel() for q in model.parameters())

    config = {"args": vars(args), "model": cfg, "n_trainable_params": n_params, "K": K,
              "data": {"n_train": len(train), "n_val": len(val), "n_test": len(test), "txt_model": train.txt_model,
                       "groups": {g: len(v) for g, v in groups.items()}, "steps_per_epoch": steps_per_epoch,
                       "negatives": args.negatives, "weight_space": args.weight_space, "site_info": site_info},
              "env": {"torch": torch.__version__, "python": platform.python_version(),
                      "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "start": datetime.now().isoformat()}}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"params {n_params:,}  K {K} ({args.negatives} negatives, weights from {args.weight_space})  steps/epoch {steps_per_epoch}  "
          f"lr {args.lr}  tau_attn {cfg['attn_temperature']:.4g} ({args.attn_score})  tau_nce {args.nce_temperature}  "
          f"loss {args.loss}{'' if args.no_weighting else ' weighted'}", flush=True)

    # ------------------------------------------------------------ patch-level monitoring
    encoder = load_text_encoder(args.txt_model, device) if (args.test_feats or wsi_requested(args)) else None
    zs_ks = tuple(int(k) for k in args.slide_zs_ks.split(","))
    cohorts = load_wsi_cohorts(args)                     # BRACS / CAMELYON16 (external WSI zero-shot)
    modes = [m.strip() for m in args.test_modes.split(",") if m.strip()]
    txt_model_name = train.txt_model

    if args.select is None:
        args.select = "quilt_val" if args.pairs else "val_recall"
    if args.select == "quilt_val" and not args.pairs:
        raise SystemExit("--select quilt_val needs --pairs")
    quilt_val = None
    if args.pairs:
        q = QuiltPairs(args.pairs, device=device)
        if q.dims != (img_dim, txt_dim):
            raise SystemExit(f"Quilt pairs dims {q.dims} != TCGA dims {(img_dim, txt_dim)}")
        if q.meta.get("txt_model") and txt_model_name and q.meta["txt_model"] != txt_model_name:
            raise SystemExit(f"Quilt captions encoded with {q.meta['txt_model']}, reports with {txt_model_name}")
        quilt_val = q.retrieval_set("val") if len(q.images["val"]) else None
        if quilt_val is None:
            raise SystemExit(f"{args.pairs} has no validation images")
        del q
    print(f"model selection: {args.select}", flush=True)

    def projection():
        sd, pcfg = model.projection_checkpoint(img_dim, txt_dim, cfg)
        pm = ProjectionModel(**pcfg).to(device).eval()
        pm.load_state_dict(sd)
        return pm, sd, pcfg

    def quilt_val_metrics():
        if quilt_val is None:
            return {}
        pm, _, _ = projection()
        with torch.no_grad():
            r = retrieval_metrics(pm, *quilt_val)
        return {f"quilt_val_{k}": v for k, v in r.items()}

    def val_eval():
        m, logits = evaluate(model, val, device, args.num_workers, return_logits=True)
        m.update({f"val_{k}": v for k, v in same_site_errors(logits, va_sites_all, va_organs_all).items()})
        return m

    def score(row):
        if args.select == "quilt_val":
            return row.get("quilt_val_mean_recall", -1.0)
        return row.get("mean_recall", -1.0)

    def patch_eval(epoch):
        out = {}
        if not ((encoder and args.test_feats) or args.arch_feats):
            return out
        pm, _, _ = projection()
        with torch.no_grad():
            if encoder and args.test_feats:
                d = run_dir / "zeroshot" / f"epoch{epoch}"
                d.mkdir(parents=True, exist_ok=True)
                prompts = {}
                zs = zero_shot(pm, encoder, args.test_feats, modes, device, d, prompts, zs_all=args.zs_all)
                (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
                out.update(zs_flat(zs))
            if args.arch_feats:
                retr = arch_retrieval(pm, args.arch_feats, txt_model_name, device)
                out.update({f"{n}_{k}": v for n, r in retr.items() for k, v in r.items() if "R@" in k})
        return out

    def wsi_eval(epoch):
        """External WSI cohorts (BRACS, CAMELYON16) zero-shot, CONCH protocol (text projection) + LIMIT protocol
        (class prompts as attention queries, this run's tau_attn), eval_slide_zeroshot.py; outputs in
        bracs_zs/epoch<e>/, c16_zs/epoch<e>/; monitoring only, never model selection."""
        if not cohorts:
            return {}
        pm, _, _ = projection()
        was_training = model.training
        out = wsi_zero_shot(cohorts, pm, encoder, zs_ks, run_dir, f"epoch{epoch}", limit_model=model,
                            limit_prefix=args.limit_prefix == "tissue")
        model.train(was_training)
        return out

    def save(path, epoch, metrics):
        torch.save({"state_dict": model.state_dict(), "model_cfg": cfg, "epoch": epoch, "val": metrics,
                    "txt_model": train.txt_model, "txt_view": args.txt_view, "source": "train_limit.py"}, path)
        _, sd, pcfg = projection()
        torch.save({"state_dict": sd, "model_cfg": pcfg, "epoch": epoch, "val": metrics, "txt_model": train.txt_model,
                    "pairs": None, "source": "train_limit.py"}, path.with_name(path.stem + "_projection.pt"))

    log_rows = []

    def write_log(row):
        """Rewrite the whole CSV each epoch, with the union of all columns seen so far."""
        log_rows.append(row)
        fields = []
        for r_ in log_rows:
            fields += [k for k in r_ if k not in fields]
        with open(run_dir / "train_log.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(log_rows)

    def summarise(prefix, row):
        keys = ["t2i_R@1", "i2t_R@1", "mean_recall", "val_err_same_site", "val_err_same_site_chance",
                "quilt_val_mean_recall", "zs_mean", "bracs_zs_7class_top10", "bracs_zs_7class_limit",
                "c16_zs_tumor_top10_auc", "c16_zs_tumor_limit_auc"]
        return prefix + "  " + "  ".join(f"{k} {row[k]:.4f}" for k in keys if k in row)

    # ------------------------------------------------------------ epoch 0 = initial model
    best, best_epoch = -1.0, 0
    if not args.no_eval_epoch0:
        print("\nepoch 0 (initial model):", flush=True)
        row = {"epoch": 0, **val_eval(), **quilt_val_metrics(), **patch_eval(0), **wsi_eval(0)}
        write_log(row)
        print(summarise("epoch   0", row), flush=True)
        if args.select != "last":
            best = score(row)
            save(run_dir / "model_best.pt", 0, row)

    # ------------------------------------------------------------ train
    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, wmeans, t_data, t_ep, t_last = [], [], 0.0, time.time(), time.time()
        wsame, wdiff = [], []
        for patches, mask, txt, idx in dl:
            t_data += time.time() - t_last
            B = patches.shape[0] // K
            patches = patches.to(device, non_blocking=True).view(B, K, *patches.shape[1:])
            mask = mask.to(device, non_blocking=True).view(B, K, -1)
            txt = txt.to(device, non_blocking=True).view(B, K, -1)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, args.warmup_steps, args.lr)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                r = model.encode_text(txt)
                s, a = model.bag_logits(r, patches, mask)
                wz = weight_inputs(r, txt)
                loss = limit_loss(s.float(), wz, weighting=not args.no_weighting, direction=args.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(loss.item())
            wmean, wmin = negative_weights(wz)
            wmeans.append(wmean)
            if not args.no_weighting:
                ws_, wd_ = weights_by_project(wz, tr_proj_code[idx].view(B, K).to(wz.device))
                wsame.append(ws_)
                wdiff.append(wd_)
            if step == 0 and not args.no_weighting and wmean < 0.1:
                print(f"  WARNING: mean negative weight {wmean:.3f}: the report embeddings in a bag are nearly "
                      f"collinear (cos ~ {1 - 2 * wmean:.2f}), so the weighting almost removes the negatives and "
                      f"there is little to learn. Compare with --no-weighting.", flush=True)
            step += 1
            t_last = time.time()
            i_ep = len(losses)
            if i_ep == 1 or (args.log_every and i_ep % args.log_every == 0):
                eff, top1, n_p = attention_stats(a, mask)
                el = t_last - t_ep
                print(f"  epoch {epoch} step {i_ep}/{steps_per_epoch}  loss {np.mean(losses[-args.log_every:]):.4f}  "
                      f"attn: {eff:.0f} eff. patches of {n_p:.0f}, top-1 {top1:.3f}  neg w {np.mean(wmeans[-args.log_every:]):.3f} "
                      f"(same project {np.nanmean(wsame[-args.log_every:]) if wsame else float('nan'):.3f}, "
                      f"other {np.nanmean(wdiff[-args.log_every:]) if wdiff else float('nan'):.3f})  "
                      f"{el / i_ep:.2f}s/step ({100 * t_data / max(el, 1e-9):.0f}% data)  "
                      f"ETA {(steps_per_epoch - i_ep) * el / i_ep / 60:.0f} min", flush=True)

        row = {"epoch": epoch, "loss": float(np.mean(losses)), "neg_weight_mean": float(np.mean(wmeans)),
               "neg_weight_same_project": float(np.nanmean(wsame)) if wsame and not np.all(np.isnan(wsame)) else float("nan"),
               "neg_weight_other_project": float(np.nanmean(wdiff)) if wdiff and not np.all(np.isnan(wdiff)) else float("nan"),
               "lr": opt.param_groups[0]["lr"],
               "epoch_s": round(time.time() - t_ep), "data_wait_s": round(t_data),
               **val_eval(), **quilt_val_metrics(), **patch_eval(epoch), **wsi_eval(epoch)}
        write_log(row)
        print(summarise(f"epoch {epoch:3d}  loss {row['loss']:.4f}  time {row['epoch_s']}s", row), flush=True)
        if args.select == "last" or score(row) > best:
            best, best_epoch = score(row), epoch
            save(run_dir / "model_best.pt", epoch, row)
    save(run_dir / "model_last.pt", args.epochs, row)

    # ------------------------------------------------------------ test (selected checkpoint)
    ck = torch.load(run_dir / "model_best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    test_metrics = evaluate(model, test, device, args.num_workers)
    final_patch = {}
    if encoder or args.arch_feats:
        print("\nevaluation of the selected checkpoint (patch-level / ARCH / WSI cohorts):", flush=True)
        final_patch = patch_eval("best")
    final_wsi = wsi_eval("best")
    print(f"selected epoch {best_epoch} ({args.select})\ntest: "
          + "  ".join(f"{k} {v:.4f}" for k, v in test_metrics.items()), flush=True)
    (run_dir / "results.json").write_text(json.dumps(
        {"selected_epoch": best_epoch, "select": args.select, "val": ck["val"], "test": test_metrics,
         "patch_eval": final_patch, **wsi_by_cohort(final_wsi), "train_time_s": round(time.time() - t0)}, indent=2, default=float))

    summary = {"run": run_dir.name, "init_txt_from": Path(args.init_txt_from).parent.name if args.init_txt_from else "",
               "negatives": args.negatives, "weight_space": args.weight_space, "K": K,
               "weighted": not args.no_weighting, "loss": args.loss,
               "sites_removed": site_info.get("rank", ""),
               **({k: round(ck["val"][k], 4) for k in ("val_err_same_site", "val_err_same_site_chance")
                   if k in ck["val"]}),
               "attn_score": args.attn_score, "tau_attn": round(cfg["attn_temperature"], 5), "lr": args.lr,
               "epochs": args.epochs, "bags_per_step": args.bags_per_step, "seed": args.seed,
               "select": args.select, "selected_epoch": best_epoch,
               **({"quilt_val_mean_recall": round(ck["val"]["quilt_val_mean_recall"], 4)}
                  if "quilt_val_mean_recall" in ck["val"] else {}),
               **{f"test_{k}": round(v, 4) for k, v in test_metrics.items()},
               **{k: round(v, 4) for k, v in final_patch.items()},
               **{k: round(v, 4) for k, v in final_wsi.items()}}
    patch_cols = patch_summary_cols(args.zs_all)
    fields = [k for k in summary if not k.startswith(("zs_", "arch_", *WSI_PREFIXES))] + patch_cols \
        + wsi_summary_columns(args, zs_ks, True)   # fixed columns across runs
    path = Path(args.runs_dir) / "summary_limit.csv"
    append_summary(path, summary, fields)
    print(f"saved run to {run_dir}")


if __name__ == "__main__":
    main()
