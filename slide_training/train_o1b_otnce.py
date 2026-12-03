#!/usr/bin/env python
"""
Objective 1-B, single-objective variant: PARTIAL OPTIMAL TRANSPORT AS THE SIMILARITY INSIDE InfoNCE.

Instead of alternating an E-step that turns the report into patch pseudo-labels with an M-step that trains on
them (train_o1b_em / train_o1b_soft / train_o1b_pot), the sentence-patch correspondence is a latent variable
that is marginalised inside one loss. A batch of B slides and their B reports gives a B x B grid of
report-against-slide scores; the loss is the symmetric InfoNCE of that grid. There is no pseudo-label, no
acceptance threshold on individual patches, no round schedule, no sentence weight and no merge rule: the plan
is recomputed exactly at every gradient step and never committed to.

    SCORE.  For report k (rows t_1..t_r, see --ot-rows) and slide k' (patches x_1..x_N), with cost
    C_ai = 1 - cos(t_a, x_i):

        V(k, k') = max_{P >= 0, P 1 <= mu, P^T 1 <= c}  <lambda - C, P>  +  eps H(P)

    i.e. the partial OT value of train_o1b_pot.py's E-step (same sinkhorn_partial solver, same NULL row /
    NULL column dummy-point construction, same mu / c / eps / lambda). V >= 0, it is 0 when no pair beats the
    price of NULL, and it grows both with how much of the report the slide explains and by how much.
    The reported score is per unit of available sentence mass, Vbar = V / (mu * r), so reports of different
    lengths are comparable.

    LOSS.  logits L[k, k'] = Vbar(k, k') / T_ot, targets = the diagonal, symmetric cross-entropy over the
    batch (report -> slide and slide -> report), plus the Quilt caption loss of Phase 1 (--quilt-weight), as
    in Eq. 1.6 of the proposal:   L = L_rep + lambda_cap L_cap.

    SCORE AND GRADIENT.  The reported V is the transported MARGIN <lambda - C, P*> at the entropic optimum,
    not the regularised objective: the two differ by the entropy term eps H(P*), which in the dummy-point
    construction is an O(eps N) offset (about eps x N for the unused patch capacity alone) and would dominate
    the score at any useful eps. The margin is also the quantity with the clean limits listed below (the
    top-K corner is a sum of margins).
    The plan is solved under no_grad and detached, and only the scalar <lambda - C(phi), P*> is
    backpropagated: no unrolling of the Sinkhorn iterations, memory independent of --ot-iters. The resulting
    gradient, -P*, is exactly Danskin's gradient of the REGULARISED optimal value, i.e. the backward pass is
    the one of the InfoNCE built on the regularised values while the forward value drops their common entropy
    offset -- the usual detached-plan convention, stated here because the two are not the same function.
    The update pulls each row towards the plan-weighted mean of the patches its OWN slide's plan selected and
    pushes it away from the plan-weighted mean of the patches selected in the OTHER slides' plans, so the
    hard negatives come from the same mechanism as the positives. --check-envelope finite-differences the
    regularised objective and compares with P*; a large error means --ot-iters / --ot-eps are too small for
    the plan to have converged, and the detached gradient is then not the gradient of anything.

    PRICE OF NULL.  The off-diagonal mass of the grid is, by construction, matched mass that belongs to
    another patient: it is simultaneously the negative term of the loss and a target-decoy false-match count.
    --ot-lambda-scope row (default) therefore calibrates one lambda per row from the batch itself, with no
    extra forward pass: for row a, lambda_a is the cost of the k*-th cheapest patch of its own slide, k*
    being the largest k whose estimated FDR against the other slides of the batch is <= --fdr (the rule of
    fdr_select in train_o1b_em.py, applied to the in-batch decoys). Rows for which no k passes get
    lambda_a = 0 and match nothing: staging, margins and history drop out on their own, and no sentence
    weight is needed because such a row contributes ~0 to V for every slide of the batch.
    This pins the count ratio at q, not the margin ratio: as the alignment improves, the matched patches of
    the own slide move further below lambda_a while the decoys stay just under it, so the diagonal grows
    relative to the off-diagonal. --ot-lambda-scope global (one price per epoch, calibrate_lambda of
    train_o1b_pot.py on decoy SLIDES) and fixed (--ot-lambda) are the controls for that choice.

    WHAT THE FAMILY CONTAINS (the ablation axis; mu = --ot-sentence-mass, c = --ot-patch-capacity):
      --ot-rows report --ot-eps 1e3                 report pooled to one mean vector      -> mean pooling,
                                                                                             LIMIT-style
      --ot-rows report --ot-sentence-mass K --ot-eps 1e-3
                                                    V = sum of the top-K positive margins -> MI-Zero / CONCH
                                                                                             top-K pooling
      --ot-rows report, intermediate eps            row of the plan = softmax over patches -> MIL-NCE
      --ot-rows sentence --ot-patch-capacity 1e6    sentences do not compete for patches
      --ot-rows sentence (default)                  one row per finding, competing for a capacity-limited
                                                    patch budget: the only configuration no published corner
                                                    contains
    One patch per slide and one row per report with the NULL disabled reduces V to the cosine, i.e. to the
    patch-caption InfoNCE of Phase 1: captions and reports differ only in the block size of the coupling.

MODEL SELECTION.  The default is --select guarded: slide zero-shot on the VALIDATION slides (patient-disjoint
from the test split, prompt-based like the test-time use, and not the training objective), rejecting any epoch
whose Quilt retrieval has fallen more than --quilt-drop below epoch 0. Quilt retrieval alone is a poor
criterion here -- it falls whenever the projector moves off the caption distribution, so it measures distance
from the initialisation -- but it is a good GUARD, because it is what keeps the prompt register usable. The
training objective's own validation metrics (val_ot_top1, val_auc_same) must not be used: they rise even in
runs where every prompt-based metric falls. Selecting on the TCGA validation split makes the TCGA test
numbers mildly optimistic; BRACS and the external cohorts stay clean, and they are what carries the claim.

Inputs, outputs, monitoring and the summary row are those of train_o1b_pot.py, so runs are
directly comparable (compare_o1b_runs.py) and the checkpoint is a train_projection-format project='text'
checkpoint that eval_slide_zeroshot.py reads unchanged. Per-epoch diagnostics are written to
ot_rows_epoch<e>.csv (one row of the transport problem per line: lambda, own / decoy matched mass, margins,
text) instead of estep_round<r>.csv.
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
import torch.nn.functional as F

from eval_slide_zeroshot import flat as flat_slide_zs
from eval_slide_zeroshot import (add_bracs_args, bracs_summary_columns, bracs_tasks_of, bracs_zero_shot, flat_bracs,
                                 load_bracs, slide_zero_shot)
from train_o1b_em import (DecoySampler, build_cache, build_concepts, e_step, encode_sentences, write_concepts)
from train_o1b_pot import calibrate_lambda, sinkhorn_partial

import pathlib, sys  # noqa: E401  (shared modules live in ../utils)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "utils"))

from projection import ProjectionModel, clip_loss
from quilt_pairs import QuiltPairs
from tcga_bags import TCGABags, split_of
from train_limit import organ_of, set_seed
from train_limit_mix import quilt_batches
from train_projection import (add_zs_all_arg, append_summary, arch_retrieval, load_text_encoder, param_groups,
                              patch_summary_cols, retrieval_metrics, zero_shot, zs_flat)
from train_slide_text import unique_dir


# ============================================================================ batches of slides
def eligible_slides(slides, counts, slide_sents):
    """Slides of `slides` that have at least one patch and one sentence."""
    return np.array([i for i in slides if counts[i] > 0 and slide_sents[i][1] > slide_sents[i][0]], dtype=np.int64)


def slide_batches(slides, slide_organ, B, rng, same_organ=False, drop_last=True):
    """Batches of B slide indices. same_organ: every batch holds slides of one organ (harder negatives, and the
    in-batch decoys become same-organ decoys); otherwise slides are shuffled across organs."""
    out = []
    groups = [slides] if not same_organ else [slides[slide_organ[slides] == o] for o in np.unique(slide_organ[slides])]
    for g in groups:
        g = rng.permutation(g)
        for s in range(0, len(g), B):
            b = g[s:s + B]
            if len(b) == B or (not drop_last and len(b) >= 2):
                out.append(b)
    return [out[k] for k in rng.permutation(len(out))]


def gather_patches(cache, counts, batch, n_patches, rng, device):
    """-> X [B, P, D] float32 (L2-normalised, zero padding), mask [B, P] bool, n [B] valid patches per slide."""
    xs = []
    for i in batch:
        c = int(counts[i])
        if c <= n_patches:
            xs.append(cache[i, :c].to(device))
        else:
            sel = torch.from_numpy(np.sort(rng.choice(c, n_patches, replace=False)))
            xs.append(cache[i, sel.to(cache.device)].to(device))
    n = torch.tensor([len(x) for x in xs], device=device)
    X = torch.nn.utils.rnn.pad_sequence([x.float() for x in xs], batch_first=True)
    mask = torch.arange(X.shape[1], device=device)[None] < n[:, None]
    return X, mask, n


def batch_rows(model, sent_feat, slide_sents, batch, concept, rows_mode, device):
    """Rows of the transport problem of every report of the batch, through the trained MLP (grad-carrying).
    rows_mode 'sentence': one row per sentence; 'concept': same-concept sentences of a report merged into one
    row (they would otherwise compete for the same patches); 'report': one row per report (mean of its
    sentence embeddings, renormalised) -- the report-level corner of the family.
    -> R [B, rmax, D], rmask [B, rmax], row_sent (list over slides of list of LongTensor sentence ids)."""
    rows, row_sent = [], []
    for i in batch:
        a, b = slide_sents[i]
        idx = torch.arange(a, b, device=device)
        z = F.normalize(model.txt_proj(sent_feat[a:b]).float(), dim=-1)
        if rows_mode == "report":
            rows.append(F.normalize(z.mean(0, keepdim=True), dim=-1))
            row_sent.append([idx])
        elif rows_mode == "concept":
            uc, inv = torch.unique(concept[a:b], return_inverse=True)
            E = torch.zeros(len(uc), z.shape[1], device=device, dtype=z.dtype).index_add_(0, inv, z)
            rows.append(F.normalize(E, dim=-1))
            row_sent.append([idx[inv == j] for j in range(len(uc))])
        else:
            rows.append(z)
            row_sent.append([idx[j:j + 1] for j in range(len(idx))])
    R = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    nr = torch.tensor([len(r) for r in rows], device=device)
    rmask = torch.arange(R.shape[1], device=device)[None] < nr[:, None]
    return R, rmask, row_sent


# ============================================================================ price of NULL, from the batch
@torch.no_grad()
def row_lambdas_in_batch(C, rmask, cmask, q, max_rank=0):
    """One price of NULL per row, calibrated against the OTHER slides of the batch (target-decoy, the rule of
    fdr_select in train_o1b_em.py applied to the in-batch decoys and to COSTS instead of scores).

    C [B, B, R, N] detached costs (C[k, k'] = report k against slide k'), rmask [B, R], cmask [B, N].
    For row a of report k, rank the patches of its own slide by increasing cost; accepting the j cheapest has
    estimated FDR  (#decoy patches cheaper) x (N_own / N_decoy) / j.  lambda_a is the cost of the k*-th
    cheapest patch, k* the largest j with FDR <= q (0 -> lambda_a = 0, the row matches nothing).
    -> lam [B, R] (0 where the row is padding or matched nothing), kstar [B, R] long."""
    B, _, Rm, N = C.shape
    lam = C.new_zeros(B, Rm)
    kstar = torch.zeros(B, Rm, dtype=torch.long, device=C.device)
    big = torch.finfo(C.dtype).max
    rank = torch.arange(1, N + 1, device=C.device, dtype=C.dtype)
    for k in range(B):
        others = [j for j in range(B) if j != k]
        if not others:
            continue
        own = C[k, k].masked_fill(~cmask[k][None], big)                       # [R, N]
        dec = C[k, others].masked_fill(~cmask[others][:, None, :], big)       # [B-1, R, N]
        dec = dec.permute(1, 0, 2).reshape(Rm, -1)                            # [R, (B-1) N]
        n_own = int(cmask[k].sum())
        n_dec = int(cmask[others].sum())
        if n_own == 0 or n_dec == 0:
            continue
        own_s, _ = own.sort(-1)
        dec_s, _ = dec.sort(-1)
        cheaper = torch.searchsorted(dec_s.contiguous(), own_s.contiguous(), right=False).to(C.dtype)
        fdr = cheaper * (n_own / n_dec) / rank
        ok = (fdr <= q) & (own_s < big)
        if max_rank:
            ok = ok & (rank <= max_rank)
        j = torch.where(ok, torch.arange(N, device=C.device)[None].expand_as(ok), -1).amax(-1)
        has = j >= 0
        lam[k] = torch.where(has, own_s.gather(-1, j.clamp_min(0)[:, None]).squeeze(-1) + 1e-6, 0.0)
        kstar[k] = torch.where(has, j + 1, 0)
    return lam * rmask.to(lam.dtype), kstar * rmask.long()


# ============================================================================ the B x B score grid
def ot_grid(R, rmask, X, cmask, lam, args, device):
    """Partial OT value of every report of the batch against every slide of the batch.

    R [B, rmax, D] rows (grad-carrying), X [B, N, D] patches, lam float, [B, rmax], or None (one price per
    row, calibrated against the other slides of the batch, row_lambdas_in_batch).
    The plans are solved under no_grad with the solver of train_o1b_pot.py and detached; only
    <lambda - C(phi), P*> carries the gradient (Danskin: dV/dC = -P*).
    -> Vbar [B, B] (grad; V per unit of available sentence mass), stats dict, per-row diagnostics."""
    B, Rm, _ = R.shape
    N = X.shape[1]
    G = B * B
    C = 1.0 - torch.einsum("kad,cid->kcai", R, X)                       # [B, B, rmax, N]
    Cd = C.detach()
    kstar = None
    if lam is None:
        lam, kstar = row_lambdas_in_batch(Cd, rmask, cmask, args.fdr, args.ot_max_rank)
    elif not isinstance(lam, float):
        lam = lam.detach()
    row_mask = rmask[:, None, :].expand(B, B, Rm).reshape(G, Rm)
    col_mask = cmask[None, :, :].expand(B, B, N).reshape(G, N)
    cap = torch.full((G,), float(args.ot_patch_capacity), device=device)
    lam_g = lam if isinstance(lam, float) else lam[:, None, :].expand(B, B, Rm).reshape(G, Rm)
    plans, errs = [], []
    with torch.no_grad():
        flat = Cd.reshape(G, Rm, N)
        for s in range(0, G, args.ot_grid_chunk):
            e = min(s + args.ot_grid_chunk, G)
            P, err = sinkhorn_partial(flat[s:e], row_mask[s:e], col_mask[s:e], float(args.ot_sentence_mass),
                                      cap[s:e], lam_g if isinstance(lam_g, float) else lam_g[s:e],
                                      args.ot_eps, args.ot_iters)
            plans.append(P)
            errs.append(err)
    P = torch.cat(plans).reshape(B, B, Rm, N)
    keep = (rmask[:, None, :, None] & cmask[None, :, None, :]).to(C.dtype)
    P = P * keep
    lam_b = lam if isinstance(lam, float) else lam[:, None, :, None]
    V = ((lam_b - C) * P).sum((-2, -1))                                 # grad flows through C only
    nr = rmask.sum(1).clamp_min(1)
    Vbar = V / (float(args.ot_sentence_mass) * nr)[:, None]

    with torch.no_grad():
        mass = P.sum((-2, -1))                                          # [B, B]
        eye = torch.eye(B, dtype=torch.bool, device=device)
        own_mass = mass[eye]
        dec_mass = mass[~eye].reshape(B, B - 1).mean(1) if B > 1 else torch.zeros_like(own_mass)
        avail = float(args.ot_sentence_mass) * nr
        ar = torch.arange(B, device=device)
        Pd = P[ar, ar]                                                  # [B, rmax, N] own-slide plans
        w = Pd.clamp(max=1.0)                                           # one patch-unit = one full witness
        hit = (w > args.ot_min_weight)
        per_patch = hit.sum(1)                                          # [B, N] rows claiming each patch
        shared = float((per_patch >= 2).sum()) / max(1.0, float((per_patch >= 1).sum()))
        row_own = Pd.sum(-1)                                            # [B, rmax] matched mass, own slide
        row_dec = (P.sum(-1).sum(1) - row_own) / max(1, B - 1)          # [B, rmax] mean over decoy slides
        matched = ((row_own > args.ot_min_row_mass) & rmask).sum().float() / rmask.sum().clamp_min(1)
        own_best = Cd[ar, ar].masked_fill(~cmask[:, None, :], float("inf")).amin(-1)
        stats = {"own_mass_frac": float((own_mass / avail).mean()),
                 "decoy_mass_frac": float((dec_mass / avail).mean()),
                 # mass ratio: the row calibration pins the COUNT ratio at --fdr, so this sits above it
                 # for soft plans (large --ot-eps), which spread mass past the k*-th patch
                 "in_batch_fdr": float(dec_mass.sum() / own_mass.sum().clamp_min(1e-9)),
                 "matched_row_frac": float(matched),
                 "shared_patch_frac": shared,
                 "vbar_own": float(Vbar.detach()[eye].mean()),
                 "vbar_decoy": float(Vbar.detach()[~eye].mean()) if B > 1 else 0.0,
                 "vbar_std": float(Vbar.detach().std()),
                 "top1": float((Vbar.detach().argmax(1) == ar).float().mean()),
                 "lambda_mean": float((lam * rmask).sum() / rmask.sum().clamp_min(1)) if not isinstance(lam, float)
                 else float(lam),
                 "lambda_set_frac": float(((lam > 0) & rmask).sum() / rmask.sum().clamp_min(1))
                 if not isinstance(lam, float) else 1.0,
                 "sinkhorn_err": max(errs) if errs else 0.0}
        rows = {"lam": (torch.full((B, Rm), float(lam), device=device) if isinstance(lam, float) else lam),
                "row_own_mass": row_own, "row_decoy_mass": row_dec, "row_best_cost": own_best,
                "row_witnesses": hit.sum(-1), "kstar": kstar}
    return Vbar, stats, rows


def ot_nce_loss(Vbar, temperature):
    """Symmetric InfoNCE over the batch: report -> slide and slide -> report, targets on the diagonal."""
    logits = Vbar / temperature
    y = torch.arange(len(Vbar), device=Vbar.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y))


@torch.no_grad()
def sinkhorn_objective(C, rmask, cmask, mu, cap, lam, eps, iters):
    """Value of the regularised objective that sinkhorn_partial solves, i.e. <Ct, P> + eps sum P (log P - 1)
    over the AUGMENTED plan of the dummy-point construction. The NULL row and column are not returned by the
    solver but are determined exactly by its marginals: a row sends mu - rowmass to NULL, a column leaves
    cap - colmass of its capacity unused, and the corner carries the matched mass.
    -> (objective [G], block plan P [G, n, N]). Its derivative with respect to C is P (Danskin)."""
    P, _ = sinkhorn_partial(C, rmask, cmask, mu, cap, lam, eps, iters)
    rm, cm = rmask.to(P.dtype), cmask.to(P.dtype)
    p_col = ((mu - P.sum(-1)) * rm).clamp_min(0)                      # [G, n] sentence mass sent to NULL
    p_row = ((cap[:, None] - P.sum(-2)) * cm).clamp_min(0)           # [G, N] unused patch capacity
    corner = P.sum((-2, -1))                                         # [G]
    lin = (C * P).sum((-2, -1)) + (p_col * lam).sum(-1)
    def h(x):
        return (torch.special.xlogy(x, x) - x).flatten(1).sum(-1) if x.dim() > 1 else torch.special.xlogy(x, x) - x
    obj = lin + eps * (h(P.flatten(1)) + h(p_col) + h(p_row) + h(corner))
    return obj, P


@torch.no_grad()
def envelope_check(R, rmask, X, cmask, lam, args, device, n_entries=6, h=1e-4):
    """Finite-difference check of dW/dC = P* on one slide of the batch, W being the regularised objective
    whose gradient the detached plan stands for. A large relative error means the plan has not converged:
    raise --ot-iters or --ot-eps. -> (max relative error, pairs tested)."""
    C = (1.0 - torch.einsum("ad,id->ai", R[0], X[0]))[None]
    rm, cm = rmask[0][None], cmask[0][None]
    cap = torch.full((1,), float(args.ot_patch_capacity), device=device)
    lam1 = lam if isinstance(lam, float) else lam[0][None]

    def value(Cx):
        obj, P = sinkhorn_objective(Cx, rm, cm, float(args.ot_sentence_mass), cap, lam1, args.ot_eps,
                                    args.ot_iters)
        return float(obj[0]), P

    _, P0 = value(C)
    flat = (P0[0] * (rm[0][:, None] & cm[0][None, :])).flatten()
    k = min(n_entries, int((flat > 0).sum()))
    if k == 0:
        return float("nan"), 0
    worst = 0.0
    for p in torch.topk(flat, k).indices.tolist():
        a, i = p // C.shape[2], p % C.shape[2]
        Cp, Cm = C.clone(), C.clone()
        Cp[0, a, i] += h
        Cm[0, a, i] -= h
        fd = (value(Cp)[0] - value(Cm)[0]) / (2 * h)
        ref = float(P0[0, a, i])
        worst = max(worst, abs(fd - ref) / max(abs(ref), 1e-8))
    return worst, k


# ============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # ---------------- data
    p.add_argument("--features-dir", required=True, help="fp16 .npy bags (stage_bags.py) or TRIDENT .h5")
    p.add_argument("--txt-feats", required=True, help="tcga_reports_<model>.pt with sent_features / sent_offsets")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--cache-patches", type=int, default=1024, help="patches per slide kept in the feature cache")
    p.add_argument("--cache-device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--resample-cache", action="store_true", help="new random patch subset at every epoch")
    p.add_argument("--min-sent-chars", type=int, default=20, help="drop shorter sentences")
    p.add_argument("--min-slide-patches", type=int, default=256,
                   help="slides with fewer cached patches do not enter a batch (their plans have less total "
                        "capacity, which would make their scores incomparable)")
    # ---------------- transport problem
    p.add_argument("--ot-rows", choices=["sentence", "concept", "report"], default="concept",
                   help="one row per sentence; per concept (same-concept sentences of a report merged, they would "
                        "otherwise compete for the same patches); or one row per report (the report-level corner)")
    p.add_argument("--ot-eps", type=float, default=0.02, help="entropic regularisation (cosine units); eps -> 0 "
                                                              "gives top-k pooling, eps -> inf mean pooling")
    p.add_argument("--ot-sentence-mass", type=float, default=32.0, help="mu: max patches' worth per row")
    p.add_argument("--ot-patch-capacity", type=float, default=1.0,
                   help="c: total mass a patch can receive (1 = a patch explains one finding; large = rows do "
                        "not compete)")
    p.add_argument("--ot-iters", type=int, default=100, help="Sinkhorn iterations (checked by --check-envelope)")
    p.add_argument("--ot-patches", type=int, default=1024, help="patches per slide inside a batch")
    p.add_argument("--ot-grid-chunk", type=int, default=256, help="problems of the B x B grid solved together")
    p.add_argument("--ot-min-weight", type=float, default=0.05, help="plan weight counting as a witness (diagnostics)")
    p.add_argument("--ot-min-row-mass", type=float, default=0.5, help="matched mass counting as a matched row "
                                                                      "(diagnostics)")
    # ---------------- price of NULL
    p.add_argument("--ot-lambda-scope", choices=["row", "global", "fixed"], default="row",
                   help="row: one price per row, target-decoy FDR against the other slides of the batch (no extra "
                        "forward pass); global: one price per epoch from decoy SLIDES (calibrate_lambda of "
                        "train_o1b_pot.py); fixed: --ot-lambda")
    p.add_argument("--fdr", type=float, default=0.1, help="target false-match rate of the lambda calibration")
    p.add_argument("--ot-lambda", type=float, default=0.3, help="price of NULL for --ot-lambda-scope fixed")
    p.add_argument("--ot-max-rank", type=int, default=0, help="cap k* at this many patches per row (0 = no cap; "
                                                             "the matched mass is bounded by mu anyway)")
    g = p.add_argument_group("global lambda calibration (--ot-lambda-scope global)")
    g.add_argument("--ot-calib-slides", type=int, default=1000)
    g.add_argument("--ot-batch", type=int, default=64, help="slides solved together during the calibration")
    g.add_argument("--ot-grid", type=int, default=16)
    g.add_argument("--ot-bisect", type=int, default=6)
    g.add_argument("--ot-min-mass", type=float, default=0.5)
    g.add_argument("--decoys", choices=["other-organ", "same-organ", "random"], default="other-organ")
    g.add_argument("--n-decoys", type=int, default=3)
    # ---------------- concepts (rows, and the merge of co-referent sentences)
    p.add_argument("--concepts", choices=["embed", "exact", "none"], default="embed")
    p.add_argument("--concept-threshold", type=float, default=0.95, help="cosine of frozen sentence embeddings")
    # ---------------- loss / optimisation
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the training slides")
    p.add_argument("--slides-per-batch", type=int, default=16, help="B: slides (and reports) per batch")
    p.add_argument("--batch-organ", choices=["mixed", "same"], default="mixed",
                   help="same: batches within one organ, so the in-batch decoys are same-organ decoys")
    p.add_argument("--ot-temperature", type=float, default=None,
                   help="temperature of the OT-score InfoNCE; default: calibrated once before training so that the "
                        "logits have unit standard deviation (--ot-scale-batches)")
    p.add_argument("--ot-scale-batches", type=int, default=20)
    p.add_argument("--temperature", type=float, default=None, help="patch-level InfoNCE temperature of the Quilt "
                                                                   "loss (default: init checkpoint's)")
    p.add_argument("--pairs", default=None, help="Quilt pairs file; required if --quilt-weight > 0")
    p.add_argument("--quilt-weight", type=float, default=1.0)
    p.add_argument("--quilt-batch-size", type=int, default=1024)
    p.add_argument("--l2sp", type=float, default=0.0, help="weight of ||theta - theta_init||^2")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--select", choices=["guarded", "slide_zs_val", "quilt_val", "val_top1", "combined",
                                        "val_auc", "last"], default="guarded",
                   help="guarded (default) = slide zero-shot on the VALIDATION slides, rejecting any epoch whose "
                        "Quilt retrieval fell more than --quilt-drop below epoch 0; slide_zs_val = the same without "
                        "the guard; quilt_val = Quilt validation retrieval -- note this is biased towards epoch 0, "
                        "since any training on report text moves the projector off the caption distribution, so it "
                        "measures distance from the initialisation rather than quality; val_top1 = report -> slide "
                        "top-1 on validation batches and val_auc = per-sentence decoy AUC are both close to the "
                        "training objective and rise even when the prompt-based metrics fall; last = no selection")
    p.add_argument("--quilt-drop", type=float, default=0.02,
                   help="guard of --select guarded: largest tolerated fall of quilt_val_mean_recall below its "
                        "epoch-0 value. The caption loss is what keeps the prompt register usable, so an epoch that "
                        "has spent it is not a candidate however well it scores on slides")
    # ---------------- model
    p.add_argument("--init-txt-from", default=None, help="train_projection-format project=text checkpoint (Quilt run)")
    p.add_argument("--txt-depth", type=int, default=2)
    p.add_argument("--txt-width", type=int, default=1024)
    p.add_argument("--no-txt-norm", action="store_true")
    # ---------------- monitoring
    p.add_argument("--test-feats", default=None)
    p.add_argument("--txt-model", default=None)
    p.add_argument("--test-modes", default="resizecrop", help="resizecrop = standard protocol (reported)")
    add_zs_all_arg(p)
    p.add_argument("--arch-feats", nargs="*", default=[])
    p.add_argument("--no-slide-zs", action="store_true")
    p.add_argument("--slide-zs-ks", default="1,5,10,50,100", help="top-j pooling (CONCH protocol; 0 = mean)")
    p.add_argument("--pancancer-min", type=int, default=10)
    p.add_argument("--val-batches", type=int, default=64, help="validation batches for the OT metrics (0 = all)")
    p.add_argument("--diag-rows-batches", type=int, default=40, help="batches whose rows go to ot_rows_epoch<e>.csv")
    p.add_argument("--diag-max-witnesses", type=int, default=64, help="cap of the per-sentence decoy rule used only "
                                                                      "for the logged val AUC diagnostic")
    p.add_argument("--check-envelope", action="store_true",
                   help="finite-difference check of dV/dC = -P* on the first batch of every epoch")
    # ---------------- misc
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--runs-dir", default="runs_o1b")
    p.add_argument("--run-name", default=None)
    add_bracs_args(p)
    args = p.parse_args()
    if args.test_feats and not args.txt_model:
        raise SystemExit("--test-feats needs --txt-model")
    if args.quilt_weight > 0 and not args.pairs:
        raise SystemExit("--quilt-weight > 0 needs --pairs (or --quilt-weight 0)")
    if args.select in ("quilt_val", "combined", "guarded") and not args.pairs:
        raise SystemExit(f"--select {args.select} needs --pairs (Quilt validation retrieval); or --select slide_zs_val")
    if args.select in ("guarded", "slide_zs_val") and (args.no_slide_zs or not args.txt_model):
        raise SystemExit(f"--select {args.select} needs slide zero-shot on the validation split: pass --txt-model "
                         f"and drop --no-slide-zs")
    if args.slides_per_batch < 2:
        raise SystemExit("--slides-per-batch must be >= 2 (the other slides of the batch are the negatives)")
    # fields of train_o1b_em.e_step / rule_select, used ONLY for the logged per-sentence decoy AUC diagnostic
    args.select_witnesses, args.max_witnesses, args.fdr_plus_one = "fdr", args.diag_max_witnesses, False
    args.same_fdr, args.spec_frac, args.specificity, args.same_decoys = 0.5, 0.3, "none", "none"
    args.intra_neg_from, args.intra_neg_pool, args.intra_negatives = 0.5, 32, 0
    args.ot_merge = args.ot_rows != "sentence"          # read by train_o1b_pot.calibrate_lambda / slide_rows

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("no GPU visible to PyTorch; --allow-cpu to force")
    cache_device = args.cache_device if device == "cuda" else "cpu"
    print(f"device: {device} ({torch.cuda.get_device_name() if device == 'cuda' else 'CPU'})", flush=True)
    run_dir = unique_dir(Path(args.runs_dir) / f"{args.run_name or 'o1b_otnce'}_{datetime.now():%m%d-%H%M}")
    print(f"run dir: {run_dir}", flush=True)

    # ------------------------------------------------------------ slides + sentences (as train_o1b_pot.py)
    txt_all = torch.load(args.txt_feats, map_location="cpu")
    for k in ("sent_features", "sent_offsets", "sent_texts"):
        if k not in txt_all:
            raise SystemExit(f"{args.txt_feats} has no '{k}': re-run extract_report_features.py")
    bags = TCGABags(args.features_dir, txt_all, "all", val_frac=args.val_frac, test_frac=args.test_frac)
    if len(bags) == 0:
        raise SystemExit("no slide has both a feature file and a report")
    S = len(bags)
    split = np.array([split_of(b, args.val_frac, args.test_frac) for b in bags.barcodes])
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    organs = [organ_of(pj) for pj in bags.projects]
    row_of = {s: i for i, s in enumerate(txt_all["slide_ids"])}
    off = txt_all["sent_offsets"]
    sf, stx = txt_all["sent_features"], txt_all["sent_texts"]
    keep_rows, slide_sents, sent_slide, n_short = [], [], [], 0
    for i, sid in enumerate(bags.slide_ids):
        r = row_of[sid]
        start = len(keep_rows)
        for j in range(int(off[r]), int(off[r + 1])):
            if len(stx[j].strip()) >= args.min_sent_chars:
                keep_rows.append(j)
            else:
                n_short += 1
        slide_sents.append((start, len(keep_rows)))
        sent_slide += [i] * (len(keep_rows) - start)
    sent_feat_cpu = sf[torch.tensor(keep_rows, dtype=torch.long)].float()
    sent_texts = [stx[j] for j in keep_rows]
    sent_slide = np.array(sent_slide, dtype=np.int64)
    sent_split = split[sent_slide] if len(sent_slide) else np.array([])
    txt_model_name = txt_all.get("model")
    del txt_all, sf
    sent_feat = sent_feat_cpu.to(device)
    img_dim, txt_dim = bags.img_dim, sent_feat.shape[1]
    n_sent = {s: int((sent_split == s).sum()) for s in ("train", "val", "test")}
    print(f"slides  train {len(idx['train']):,}  val {len(idx['val']):,}  test {len(idx['test']):,}  |  sentences "
          f"train {n_sent['train']:,}  val {n_sent['val']:,}  ({n_short:,} shorter than {args.min_sent_chars} chars "
          f"dropped)  {len(sent_texts) / S:.1f} per slide", flush=True)

    # ------------------------------------------------------------ concepts (rows / merge of co-referent sentences)
    concept = torch.arange(len(sent_texts))
    if args.ot_rows == "report":                       # one row per report: merge every sentence of a slide
        concept = torch.from_numpy(sent_slide.copy())
    elif args.ot_rows == "concept" and args.concepts != "none":
        t0 = time.time()
        tr = np.flatnonzero(sent_split == "train")
        c_tr = build_concepts([sent_texts[j] for j in tr], sent_feat_cpu[tr], args.concepts,
                              args.concept_threshold, device)
        concept = torch.arange(len(sent_texts)) + int(c_tr.max()) + 1 if len(tr) else concept
        concept[torch.from_numpy(tr)] = c_tr
        sizes, top = write_concepts(run_dir / "concepts.csv", c_tr, [sent_texts[j] for j in tr])
        print(f"concepts ({args.concepts}, thr {args.concept_threshold}): {len(sizes):,} concepts for "
              f"{len(tr):,} training sentences in {time.time() - t0:.0f}s; {int((sizes > 1).sum()):,} with >1 "
              f"sentence, covering {sizes[sizes > 1].sum() / max(1, sizes.sum()):.1%} of sentences", flush=True)
        for n_, t_ in top:
            print(f"    {n_:6d}  {t_[:110]}")
    concept_dev = concept.to(device)

    # ------------------------------------------------------------ patch cache
    t0 = time.time()
    est_gb = S * args.cache_patches * img_dim * 2 / 1e9
    print(f"building patch cache: {S:,} slides x {args.cache_patches} patches ({est_gb:.1f} GB, {cache_device})",
          flush=True)
    cache, counts = build_cache(bags, args.cache_patches, args.seed, 0, cache_device, args.num_workers)
    counts_l = counts.tolist()
    print(f"  done in {time.time() - t0:.0f}s; patches per slide: median {int(np.median(counts_l))}, "
          f"min {min(counts_l)}", flush=True)

    # ------------------------------------------------------------ model
    cfg = dict(img_dim=img_dim, txt_dim=txt_dim, project="text", embed_dim=None, depth=args.txt_depth,
               width=args.txt_width, norm=not args.no_txt_norm, dropout=0.0, init_temperature=0.07,
               learn_temperature=True)
    init = None
    if args.init_txt_from:
        init = torch.load(args.init_txt_from, map_location="cpu")
        c = init["model_cfg"]
        if c.get("project") != "text" or (c["img_dim"], c["txt_dim"]) != (img_dim, txt_dim):
            raise SystemExit(f"--init-txt-from must be a project=text checkpoint with dims {img_dim}/{txt_dim}")
        if init.get("txt_model") and txt_model_name and init["txt_model"] != txt_model_name:
            raise SystemExit(f"--init-txt-from was trained with {init['txt_model']}, reports use {txt_model_name}")
        cfg.update({k: c[k] for k in ("depth", "width", "norm", "dropout") if k in c})
    else:
        print("WARNING: no --init-txt-from: the plans of the first batches are noise")
    T = args.temperature
    if T is None:
        T = 1.0 / float(init["state_dict"]["logit_scale"].exp()) if init is not None and \
            "logit_scale" in init["state_dict"] else 0.07
    cfg["init_temperature"] = T
    model = ProjectionModel(**cfg).to(device)
    if init is not None:
        model.load_state_dict(init["state_dict"])
        print(f"text MLP initialised from {args.init_txt_from} (depth {cfg['depth']}, width {cfg['width']})")
    with torch.no_grad():
        model.logit_scale.fill_(math.log(1.0 / T))
    model.logit_scale.requires_grad_(False)                                  # fixed temperature
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    theta0 = [q.detach().clone() for q in model.txt_proj.parameters()] if args.l2sp > 0 else None

    quilt = quilt_val = q_stream = None
    if args.pairs:                                   # Quilt val retrieval (selection) even with --quilt-weight 0
        quilt = QuiltPairs(args.pairs, device=device)
        if quilt.dims != (img_dim, txt_dim):
            raise SystemExit(f"Quilt pairs dims {quilt.dims} != TCGA dims {(img_dim, txt_dim)}")
        if quilt.meta.get("txt_model") and txt_model_name and quilt.meta["txt_model"] != txt_model_name:
            raise SystemExit(f"Quilt captions encoded with {quilt.meta['txt_model']}, reports with {txt_model_name}")
        quilt_val = quilt.retrieval_set("val") if len(quilt.images["val"]) else None
        if args.select == "quilt_val" and quilt_val is None:
            raise SystemExit(f"{args.pairs} has no validation images: --select quilt_val is not possible")
        if args.quilt_weight > 0:
            args.quilt_batch_size = min(args.quilt_batch_size, len(quilt.images["train"]))
            q_stream = quilt_batches(quilt, args.quilt_batch_size)

    # ------------------------------------------------------------ batching
    organ_ids = {o: k for k, o in enumerate(sorted(set(organs)))}
    slide_organ_np = np.array([organ_ids[o] for o in organs], dtype=np.int64)
    cnt_np = np.asarray(counts_l)
    small = {s: int((cnt_np[idx[s]] < args.min_slide_patches).sum()) for s in ("train", "val")}

    def pool(split_name):
        e = eligible_slides(idx[split_name], counts_l, slide_sents)
        return e[np.asarray(counts_l)[e] >= args.min_slide_patches]

    train_pool, val_pool = pool("train"), pool("val")
    print(f"batches of B = {args.slides_per_batch} slides ({args.batch_organ} organ), {args.ot_patches} patches per "
          f"slide: {len(train_pool):,} training / {len(val_pool):,} validation slides usable "
          f"({small['train']:,} + {small['val']:,} below --min-slide-patches {args.min_slide_patches})", flush=True)
    if len(train_pool) < args.slides_per_batch:
        raise SystemExit("not enough usable training slides for one batch")

    config = {"args": vars(args), "model_cfg": cfg, "temperature": T,
              "data": {"n_slides": {k: len(v) for k, v in idx.items()}, "n_sentences": n_sent,
                       "n_usable": {"train": len(train_pool), "val": len(val_pool)},
                       "txt_model": txt_model_name, "cache_gb": est_gb},
              "env": {"torch": torch.__version__, "python": platform.python_version(),
                      "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "start": datetime.now().isoformat()}}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    # ------------------------------------------------------------ monitoring
    encoder = load_text_encoder(args.txt_model, device) if args.txt_model else None
    modes = [m.strip() for m in args.test_modes.split(",") if m.strip()]
    zs_ks = tuple(int(k) for k in args.slide_zs_ks.split(","))
    bracs_tasks = bracs_tasks_of(args)
    bracs = load_bracs(args) if encoder is not None and not args.no_slide_zs else None
    val_samplers = {m: DecoySampler(idx["val"], organs, m, args.n_decoys, args.seed + 1, bags.projects)
                    for m in ("other-organ", "same-organ")}
    calib_rng = np.random.default_rng(args.seed + 2)
    calib = np.sort(calib_rng.choice(train_pool, min(args.ot_calib_slides, len(train_pool)), replace=False))
    calib_sampler = DecoySampler(train_pool, organs, args.decoys, args.n_decoys, args.seed + 3)
    state = {"lam": None if args.ot_lambda_scope == "row" else float(args.ot_lambda), "T_ot": args.ot_temperature}

    def calibrate_global(tag=""):
        """One price of NULL per epoch, from decoy SLIDES (train_o1b_pot.calibrate_lambda)."""
        t0 = time.time()
        calib_sampler.rng = np.random.default_rng(args.seed + 3)
        zt = encode_sentences(model, sent_feat)
        lam, fdr_c, mass, _ = calibrate_lambda(zt, cache, counts_l, slide_sents, calib, calib_sampler,
                                               concept_dev, args, device)
        state.update(lam=float(lam) if lam is not None else float(args.ot_lambda),
                     calib_fdr=fdr_c, calib_mass=mass)
        print(f"  lambda {state['lam']:.4f} (cosine > {1 - state['lam']:.4f}), plan FDR {fdr_c:.3f}, matched mass "
              f"{mass:.1f} patches/slide  ({time.time() - t0:.0f}s){tag}", flush=True)

    def run_batches(slides, n_batches, seed, train=False, collect_rows=None, epoch=0):
        """One pass of batches. train=False: no grad, metrics only. -> dict of means."""
        brng = np.random.default_rng(seed)
        batches = slide_batches(slides, slide_organ_np, args.slides_per_batch, brng,
                                args.batch_organ == "same")
        if n_batches:
            batches = batches[:n_batches]
        acc, losses, qls, regs, mrr = [], [], [], [], []
        model.train() if train else model.eval()
        for nb, b in enumerate(batches):
            with torch.enable_grad() if train else torch.no_grad():
                R, rmask, row_sent = batch_rows(model, sent_feat, slide_sents, b, concept_dev, args.ot_rows, device)
                X, cmask, _ = gather_patches(cache, counts_l, b, args.ot_patches, brng, device)
                Vbar, st, rows = ot_grid(R, rmask, X, cmask, state["lam"], args, device)
                if nb == 0 and train and args.check_envelope:
                    err, n_e = envelope_check(R.detach(), rmask, X, cmask, rows["lam"], args, device)
                    st["envelope_err"] = err
                    print(f"    envelope check on {n_e} pairs: max relative error {err:.2e}"
                          f"{'  <- raise --ot-iters' if err > 0.05 else ''}", flush=True)
                loss = ot_nce_loss(Vbar, state["T_ot"])
                l_q = torch.zeros((), device=device)
                if train and q_stream is not None:
                    q_img, q_txt = next(q_stream)
                    l_q = clip_loss(F.normalize(q_img.float(), dim=-1),
                                    F.normalize(model.txt_proj(q_txt).float(), dim=-1), 1.0 / T)
                total_loss = loss + args.quilt_weight * l_q
                reg = torch.zeros((), device=device)
                if train and theta0 is not None:
                    reg = sum(((q - q0) ** 2).sum() for q, q0 in zip(model.txt_proj.parameters(), theta0))
                    total_loss = total_loss + args.l2sp * reg
            if train:
                opt.zero_grad(set_to_none=True)
                total_loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            with torch.no_grad():
                d = Vbar.detach()
                rank = (d > d.diag()[:, None]).sum(1) + 1
                mrr.append(float((1.0 / rank.float()).mean()))
            acc.append(st)
            losses.append(float(loss))
            qls.append(float(l_q))
            regs.append(float(reg))
            if collect_rows is not None and nb < args.diag_rows_batches:
                for k, i in enumerate(b):
                    for a in range(int(rmask[k].sum())):
                        sents = row_sent[k][a]
                        collect_rows.append([epoch, bags.slide_ids[i], bags.projects[i], a, len(sents),
                                             round(float(rows["lam"][k, a]), 5),
                                             int(rows["kstar"][k, a]) if rows["kstar"] is not None else "",
                                             int(rows["row_witnesses"][k, a]),
                                             round(float(rows["row_own_mass"][k, a]), 3),
                                             round(float(rows["row_decoy_mass"][k, a]), 3),
                                             round(float(rows["row_best_cost"][k, a]), 4),
                                             sent_texts[int(sents[0])][:200]])
        keys = sorted({k for s in acc for k in s})
        out = {k: float(np.mean([s[k] for s in acc if k in s])) for k in keys}
        out.update(loss=float(np.mean(losses)) if losses else float("nan"),
                   loss_quilt=float(np.mean(qls)) if qls else float("nan"),
                   l2sp=float(np.mean(regs)) if regs else 0.0,
                   mrr=float(np.mean(mrr)) if mrr else float("nan"), n_batches=len(acc))
        return out

    def val_stats():
        out = {f"val_ot_{k}": v for k, v in run_batches(val_pool, args.val_batches, args.seed + 11).items()}
        zt = encode_sentences(model, sent_feat)
        for m, smp in val_samplers.items():                      # per-sentence decoy AUC (diagnostic, as pot)
            smp.rng = np.random.default_rng(args.seed + 1)
            e = e_step(zt, cache, counts_l, slide_sents, idx["val"], smp, args, device, select=m == args.decoys)
            tag = {"other-organ": "other", "same-organ": "same"}[m]
            out[f"val_auc_{tag}"] = float(np.nanmean(e["auc"].numpy())) if len(e["auc"]) else float("nan")
            if m == args.decoys and len(e["n_sel"]):
                out["val_hard_null_rate"] = float((e["n_sel"] == 0).float().mean())
        if state["lam"] is not None:
            out["lambda"] = state["lam"]
        return out

    def patch_eval(tag):
        out = {}
        model.eval()
        with torch.no_grad():
            if quilt_val is not None:
                out.update({f"quilt_val_{k}": v for k, v in retrieval_metrics(model, *quilt_val).items()})
            if encoder is not None and args.test_feats:
                d = run_dir / "zeroshot" / f"epoch{tag}"
                d.mkdir(parents=True, exist_ok=True)
                prompts = {}
                zs = zero_shot(model, encoder, args.test_feats, modes, device, d, prompts, zs_all=args.zs_all)
                (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
                out.update(zs_flat(zs))
            if args.arch_feats:
                retr = arch_retrieval(model, args.arch_feats, txt_model_name, device)
                out.update({f"{n}_{k}": v for n, r in retr.items() for k, v in r.items() if "R@" in k})
        return out

    def slide_zs(split_name, tag):
        if encoder is None or args.no_slide_zs or len(idx[split_name]) == 0:
            return {}
        d = run_dir / "slide_zs" / f"{split_name}_epoch{tag}"
        d.mkdir(parents=True, exist_ok=True)
        slides = ((int(i), cache[i, :counts_l[i]]) for i in idx[split_name] if counts_l[i] > 0)
        res = slide_zero_shot(model, encoder, slides, bags.projects, device, zs_ks, args.pancancer_min, out_dir=d)
        (d / "results.json").write_text(json.dumps(res, indent=2))
        return {k.replace("slide_zs_", f"slide_zs_{split_name}_"): v for k, v in flat_slide_zs(res).items()}

    def bracs_zs(tag):
        """BRACS WSI zero-shot (CONCH protocol); monitoring only, never model selection."""
        if bracs is None:
            return {}
        d = run_dir / "bracs_zs" / f"epoch{tag}"
        d.mkdir(parents=True, exist_ok=True)
        prompts = {}
        res = bracs_zero_shot(model, encoder, bracs, zs_ks, d, bracs_tasks, prompts)
        (d / "results.json").write_text(json.dumps(res, indent=2))
        (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
        return flat_bracs(res)

    def evaluate_epoch(ep):
        return {**val_stats(), **patch_eval(ep), **slide_zs("val", ep), **bracs_zs(ep)}

    def score(row):
        t1, q = row.get("val_ot_top1", -1.0), row.get("quilt_val_mean_recall", -1.0)
        sz = row.get("slide_zs_val_mean_top10", -1.0)
        if args.select == "guarded":
            q0 = state.get("quilt0")
            if q0 is not None and not math.isnan(q0) and q < q0 - args.quilt_drop:
                return -1e9                      # the caption anchor is spent: not a candidate
            return sz
        return {"slide_zs_val": sz, "val_top1": t1, "quilt_val": q, "combined": 0.5 * (t1 + q),
                "val_auc": row.get("val_auc_same", -1.0), "last": 0.0}[args.select]

    def save(path, ep, metrics):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "model_cfg": cfg,
                    "epoch": ep, "val": metrics, "txt_model": txt_model_name, "pairs": args.pairs,
                    "ot_temperature": state["T_ot"], "source": "train_o1b_otnce.py"}, path)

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
        names = [("val_ot_top1", "val top1"), ("val_ot_in_batch_fdr", "in-batch FDR"),
                 ("val_auc_other", "val AUC other"), ("val_auc_same", "same"),
                 ("quilt_val_mean_recall", "quilt val R"), ("zs_mean", "patch zs (mean of 7)"),
                 ("slide_zs_val_mean_top10", "slide zs (top10)"),
                 ("bracs_zs_3class_top10", "BRACS-3 zs (top10)"), ("bracs_zs_7class_top10", "BRACS-7")]
        return prefix + "  " + "  ".join(f"{n} {row[k]:.4f}" for k, n in names if k in row)

    # ------------------------------------------------------------ lambda and temperature, then epoch 0
    if args.ot_lambda_scope == "global":
        print("\ncalibrating the global price of NULL:", flush=True)
        calibrate_global()
    if state["T_ot"] is None:
        state["T_ot"] = 1.0
        r0 = run_batches(train_pool, args.ot_scale_batches, args.seed + 21)
        sd, mr = r0.get("vbar_std", 0.0), r0.get("matched_row_frac", 0.0)
        # A price of NULL that matches nothing makes every score 0, so the unit-variance calibration would
        # divide by ~0 and the run would train on exploded logits instead of failing. Stop instead.
        if sd < 1e-6 or mr < 0.01:
            raise SystemExit(
                f"the initial plans match almost nothing (score std {sd:.2e}, matched rows {mr:.1%}): the "
                f"price of NULL is too strict for this model, so the OT score carries no signal. Raise "
                f"--fdr / --ot-eps / --ot-sentence-mass, or lower --ot-lambda; with --ot-lambda-scope fixed "
                f"check that --ot-lambda exceeds the typical cost (1 - cosine) of a true match.")
        state["T_ot"] = sd
        print(f"OT-score temperature calibrated to {state['T_ot']:.5f} on {r0['n_batches']} batches "
              f"(unit-variance logits; Vbar own {r0['vbar_own']:.4f} vs decoy {r0['vbar_decoy']:.4f}, "
              f"matched rows {mr:.1%})", flush=True)
    else:
        print(f"OT-score temperature fixed to {state['T_ot']:.5f}", flush=True)
    print(f"\nrows {args.ot_rows}  |  eps {args.ot_eps:g}  mu {args.ot_sentence_mass:g}  c "
          f"{args.ot_patch_capacity:g}  lambda scope {args.ot_lambda_scope} (FDR {args.fdr})  |  B "
          f"{args.slides_per_batch} ({args.batch_organ} organ)  lr {args.lr}  Quilt weight {args.quilt_weight}",
          flush=True)

    print("\nepoch 0 (initial model):", flush=True)
    row = {"round": 0, **evaluate_epoch(0)}
    state["quilt0"] = row.get("quilt_val_mean_recall", float("nan"))
    write_log(row)
    print(summarise("epoch   0", row), flush=True)
    best, best_epoch = score(row), 0
    if args.select != "last":
        save(run_dir / "model_best.pt", 0, row)

    # ------------------------------------------------------------ training
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        if args.resample_cache and ep > 1:
            t0 = time.time()
            cache, counts = build_cache(bags, args.cache_patches, args.seed, ep, cache_device, args.num_workers,
                                        out=cache, counts=counts)
            counts_l = counts.tolist()
            print(f"  patch cache resampled in {time.time() - t0:.0f}s", flush=True)
        if args.ot_lambda_scope == "global":
            calibrate_global(f"  [epoch {ep}]")
        model.train()
        t0 = time.time()
        diag_rows = []
        tr = run_batches(train_pool, args.steps_per_epoch, args.seed + 100 + ep, train=True,
                         collect_rows=diag_rows, epoch=ep)
        with open(run_dir / f"ot_rows_epoch{ep}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch", "slide_id", "project", "row", "n_sentences", "lambda", "k_star", "witnesses",
                        "own_mass", "decoy_mass", "best_cost", "text"])
            w.writerows(diag_rows)
        print(f"  epoch {ep}: {tr['n_batches']} steps  loss {tr['loss']:.4f}  quilt {tr['loss_quilt']:.4f}  "
              f"top1 {tr['top1']:.3f}  matched rows {tr['matched_row_frac']:.1%}  own mass "
              f"{tr['own_mass_frac']:.3f} vs decoy {tr['decoy_mass_frac']:.3f} (in-batch FDR "
              f"{tr['in_batch_fdr']:.3f})  shared patches {tr['shared_patch_frac']:.1%}  Sinkhorn err "
              f"{tr['sinkhorn_err']:.1e}  ({time.time() - t0:.0f}s)", flush=True)
        row = {"round": ep, **{f"train_{k}": v for k, v in tr.items()},
               "epoch_s": round(time.time() - t0), **evaluate_epoch(ep)}
        write_log(row)
        print(summarise(f"epoch {ep:3d}  loss {row['train_loss']:.4f}  quilt {row['train_loss_quilt']:.4f}", row),
              flush=True)
        if args.select == "last" or score(row) > best:
            best, best_epoch = score(row), ep
            save(run_dir / "model_best.pt", ep, row)
    save(run_dir / "model_last.pt", log_rows[-1]["round"], log_rows[-1])

    # ------------------------------------------------------------ selected checkpoint: final evaluation
    ck = torch.load(run_dir / "model_best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    print(f"\nselected epoch {best_epoch} ({args.select}); final evaluation:", flush=True)
    final = {**patch_eval("best"), **slide_zs("test", "best"), **bracs_zs("best")}
    (run_dir / "results.json").write_text(json.dumps(
        {"selected_epoch": best_epoch, "select": args.select, "val": ck["val"], "final": final,
         "train_time_s": round(time.time() - t_start)}, indent=2, default=float))

    summary = {"run": run_dir.name,
               "init_txt_from": Path(args.init_txt_from).parent.name if args.init_txt_from else "",
               "ot_rows": args.ot_rows, "ot_eps": args.ot_eps, "ot_sentence_mass": args.ot_sentence_mass,
               "ot_patch_capacity": args.ot_patch_capacity, "ot_lambda_scope": args.ot_lambda_scope,
               "fdr": args.fdr, "ot_lambda": args.ot_lambda, "ot_iters": args.ot_iters,
               "ot_temperature": round(state["T_ot"], 6), "slides_per_batch": args.slides_per_batch,
               "ot_patches": args.ot_patches,
               "batch_organ": args.batch_organ, "quilt_weight": args.quilt_weight, "l2sp": args.l2sp,
               "lr": args.lr, "epochs": args.epochs, "seed": args.seed, "select": args.select,
               "quilt_drop": args.quilt_drop, "selected_epoch": best_epoch,
               **{k: round(ck["val"][k], 4) for k in ("lambda", "val_ot_top1", "val_ot_mrr", "val_ot_in_batch_fdr",
                                                      "val_ot_matched_row_frac", "val_ot_shared_patch_frac",
                                                      "val_auc_other", "val_auc_same", "val_hard_null_rate",
                                                      "quilt_val_mean_recall") if k in ck["val"]},
               **{k: round(v, 4) for k, v in final.items()}}
    patch_cols = patch_summary_cols(args.zs_all)
    slide_cols = [f"slide_zs_test_{t}_{'mean' if k == 0 else f'top{k}'}" for t in ("lung", "kidney", "brain",
                                                                                   "pancancer", "mean") for k in zs_ks]
    base = [k for k in summary if not k.startswith(("zs_", "arch_", "slide_zs_", "bracs_zs_", "quilt_val_i",
                                                    "quilt_val_t"))]
    append_summary(Path(args.runs_dir) / "summary_o1b_otnce.csv", summary,
                   base + patch_cols + slide_cols + bracs_summary_columns(zs_ks, False, bracs_tasks))
    print(f"saved run to {run_dir}")


if __name__ == "__main__":
    main()
