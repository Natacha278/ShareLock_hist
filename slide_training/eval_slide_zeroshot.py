#!/usr/bin/env python
"""
Slide-level zero-shot classification with a text projection, no training: TCGA (test split of the
slide-report pairs), BRACS whole-slide images (official split) and CAMELYON16 (lymph-node metastases, 399 slides),
with two protocols.

1) CONCH protocol (all methods) -- a re-implementation of mahmoodlab/CONCH conch/downstream/zeroshot_path.py
   (zero_shot_classifier + topj_pooling + run_mizero = MI-Zero), with frozen UNI2-h patches instead of CONCH:
     * class embedding: every (synonym x template) prompt -> text encoder -> projection -> L2-normalise; mean
       over all synonyms and templates; L2-normalise. CONCH's 22 templates (zeroshot_prompts.TEMPLATES are
       identical), class synonyms below / in zeroshot_prompts.CLASSES (TCGA lung = CONCH's own NSCLC prompts)
     * patch embedding: model.encode_image(patch) (= L2-normalised raw UNI2-h patch for project="text")
     * patch logits = cosine with each class; slide logit of a class = mean of its top-j patch logits,
       j in (1, 5, 10, 50, 100) as in CONCH (0 = mean over all patches, an extra not in CONCH); prediction = argmax
     * metrics as run_mizero: accuracy, balanced accuracy, Cohen's kappa, quadratic-weighted kappa, ROC AUC
       (binary: p(class 1); multi-class: one-vs-one macro) on softmax(pooled logits x exp(logit_scale)),
       weighted F1; plus per-class recall and the confusion matrix
2) LIMIT protocol ("Beyond Sparse Captions", NeurIPS 2026, Sec. 3.3 Eq. 5), for train_limit.py /
   train_limit_mix.py models: each candidate class text c_k is the attention query over ALL patches of the
   slide, with the run's own report-conditioned attention (Eq. 1: softmax_i(v_i . c_k / tau_attn), its
   tau_attn and attn_score), h_W(c_k) = sum_i a_i v_i, prediction = argmax_k cos(h_W(c_k), c_k).
     * prompts: tissue type prepended to every synonym ("breast tissue, ductal carcinoma in situ"), the CPath
       convention the paper follows (--limit-prefix none to drop it); same templates, ensembled as one query
       per class: mean of the L2-normalised prompt embeddings, rescaled to their mean norm (the raw dot product
       in Eq. 1 depends on the query norm, which tau_attn was calibrated for)
     * same metrics; probabilities for the AUC = softmax(cos / tau_nce)
     * results under "<task>/limit"

Tasks
  TCGA (labels = TCGA project; a task is skipped with fewer than 2 classes present):
    lung LUAD/LUSC, kidney KIRC/KIRP/KICH, brain GBM/LGG,
    pancancer = every project with >= --pancancer-min slides (COAD+READ merged into colorectal)
    Use the TEST split (default): split by patient like training, so neither slides nor reports were seen.
  BRACS (official split, default test = 87 slides, the ABMIL baseline's test set; zero-shot needs no
    training data, so --bracs-split all is also valid):
    3class benign / atypical / malignant, 7class N PB UDH FEA ADH DCIS IC (zeroshot_prompts.CLASSES)
  CAMELYON16 (camelyon16_wsi.py; labels and lesion stage from an annotation CSV such as
    $SCRATCH/camelyon16/CAMELYON16.csv; default --c16-split all = the 399 slides, test = official 129), binary
    normal / tumor (zeroshot_prompts.CLASSES["camelyon16"]; class 1 = tumor, so the AUC scores p(tumor)):
    tumor = every slide; macro / micro / itc = normal slides + the tumor slides of that lesion stage (--c16-tasks,
    default tumor,macro,micro). Tumour is often a tiny fraction of a positive slide (half the positives are
    micrometastases), so mean pooling is expected near chance and small top-j to carry the signal; the normal
    top-j logit is nearly constant across slides, so the decision is a threshold on the tumour score: read the AUC
    (threshold-free) first, balanced accuracy depends on prompt calibration.

Checkpoints: any train_projection-format checkpoint (project="text"): Quilt runs (model_best.pt),
train_slide_text / train_limit / train_limit_mix (*_projection.pt), train_o1b_* (model_best.pt). A LIMIT
run's full model_best.pt (or its *_projection.pt with model_best.pt next to it) adds the LIMIT protocol.

Results go to <out-dir> (default <checkpoint folder>/slide_zs_<timestamp>/): results.json, prompts.json,
metrics_<task>.csv (one row per pooling), confusion_<task>_<pooling>.csv, predictions_bracs_<task>.csv;
c16/ adds predictions_c16_<task>.csv and scores.csv (per slide: label, lesion stage, tumour area, number of patches
and the pooled margin cos(tumor) - cos(normal) of every pooling, for AUC versus tumour burden);
one row is appended to <runs-dir>/summary_slide_zs.csv (balanced accuracies; ROC AUC for BRACS / CAMELYON16).

Examples:
  # TCGA + BRACS + CAMELYON16, any method
  python eval_slide_zeroshot.py --ckpt .../runs_o1b/<run>/model_best.pt --txt-model .../weights/BioLORD-2023 \
    --features-dir $SLURM_TMPDIR/bags --txt-feats .../tcga_reports_BioLORD-2023.pt \
    --bracs-features-dir $SCRATCH/bracs_trident/20x_256px_0px_overlap/features_uni_v2 \
    --bracs-labels .../runs_abmil/bracs_uni2h_abmil/labels.csv \
    --c16-features-dir $SCRATCH/c16_uni_bags_fp16 --c16-labels $SCRATCH/camelyon16/CAMELYON16.csv
  # CAMELYON16 only, on the held-out slides of a few-shot seed
  python eval_slide_zeroshot.py --ckpt ... --txt-model ... --c16-features-dir ... --c16-labels ... \
    --c16-slide-list .../fewshot_seed0_test.csv
  # BRACS only, LIMIT run (CONCH + LIMIT protocols)
  python eval_slide_zeroshot.py --ckpt .../runs_limit/<run>/model_best.pt --txt-model .../BioLORD-2023 \
    --bracs-features-dir ... --bracs-wsi-root $SCRATCH/bracs/BRACS_WSI
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pathlib, sys  # noqa: E401  (shared modules live in ../utils)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "utils"))

from zeroshot_prompts import CLASSES, TEMPLATES

CONCH_TOPJ = (1, 5, 10, 50, 100)
DEFAULT_KS = CONCH_TOPJ
METRICS = ("acc", "bacc", "kappa", "weighted_kappa", "roc_auc", "weighted_f1")

# TCGA project -> class descriptions (synonyms; each combined with every template).
# LUAD / LUSC: CONCH's own prompts (CONCH/prompts/nsclc_prompts_all_per_class.json).
PROJECT_CLASSES = {
    "ACC": ["adrenocortical carcinoma"],
    "BLCA": ["urothelial carcinoma of the bladder", "bladder urothelial carcinoma"],
    "BRCA": ["invasive breast carcinoma", "breast cancer"],
    "CESC": ["cervical squamous cell carcinoma", "cervical cancer"],
    "CHOL": ["cholangiocarcinoma", "bile duct carcinoma"],
    "COLORECTAL": ["colorectal adenocarcinoma", "colon adenocarcinoma"],
    "DLBC": ["diffuse large B-cell lymphoma"],
    "ESCA": ["esophageal carcinoma", "esophageal adenocarcinoma or squamous cell carcinoma"],
    "GBM": ["glioblastoma", "glioblastoma multiforme"],
    "HNSC": ["head and neck squamous cell carcinoma"],
    "KICH": ["chromophobe renal cell carcinoma"],
    "KIRC": ["clear cell renal cell carcinoma"],
    "KIRP": ["papillary renal cell carcinoma"],
    "LGG": ["lower grade glioma", "low-grade glioma", "diffuse astrocytoma or oligodendroglioma"],
    "LIHC": ["hepatocellular carcinoma", "liver cancer"],
    "LUAD": ["adenocarcinoma", "lung adenocarcinoma", "adenocarcinoma of the lung", "LUAD"],
    "LUSC": ["squamous cell carcinoma", "lung squamous cell carcinoma", "squamous cell carcinoma of the lung", "LUSC"],
    "MESO": ["mesothelioma", "malignant pleural mesothelioma"],
    "OV": ["ovarian serous carcinoma", "high-grade serous ovarian carcinoma"],
    "PAAD": ["pancreatic adenocarcinoma", "pancreatic ductal adenocarcinoma"],
    "PCPG": ["pheochromocytoma or paraganglioma"],
    "PRAD": ["prostate adenocarcinoma"],
    "SARC": ["sarcoma", "soft tissue sarcoma"],
    "SKCM": ["cutaneous melanoma", "skin melanoma"],
    "STAD": ["gastric adenocarcinoma", "stomach adenocarcinoma"],
    "TGCT": ["testicular germ cell tumor"],
    "THCA": ["papillary thyroid carcinoma", "thyroid carcinoma"],
    "THYM": ["thymoma"],
    "UCEC": ["uterine endometrial carcinoma", "endometrioid carcinoma of the uterus"],
    "UCS": ["uterine carcinosarcoma"],
    "UVM": ["uveal melanoma"],
}
# tissue type prepended to the class names for the LIMIT protocol ("<tissue> tissue, <class name>")
PROJECT_TISSUE = {
    "ACC": "adrenal gland", "BLCA": "bladder", "BRCA": "breast", "CESC": "cervix", "CHOL": "bile duct",
    "COLORECTAL": "colorectal", "DLBC": "lymph node", "ESCA": "esophagus", "GBM": "brain", "HNSC": "head and neck",
    "KICH": "kidney", "KIRC": "kidney", "KIRP": "kidney", "LGG": "brain", "LIHC": "liver", "LUAD": "lung",
    "LUSC": "lung", "MESO": "pleura", "OV": "ovary", "PAAD": "pancreas", "PCPG": "adrenal gland",
    "PRAD": "prostate", "SARC": "soft tissue", "SKCM": "skin", "STAD": "stomach", "TGCT": "testis",
    "THCA": "thyroid", "THYM": "thymus", "UCEC": "uterus", "UCS": "uterus", "UVM": "eye",
}
SUBTYPE_TASKS = {"lung": ["LUAD", "LUSC"], "kidney": ["KIRC", "KIRP", "KICH"], "brain": ["GBM", "LGG"]}
TCGA_TASKS = ("lung", "kidney", "brain", "pancancer")
BRACS_TASKS = ("3class", "7class")
BRACS_CLASSES = {"7class": CLASSES["bracs"], "3class": CLASSES["bracs_3class"]}
C16_TASKS = ("tumor", "macro", "micro", "itc")           # camelyon16_wsi.TASKS
C16_DEFAULT_TASKS = ("tumor", "macro", "micro")
C16_CLASSES = CLASSES["camelyon16"]                      # {"normal": [...], "tumor": [...]}, in that order
C16_TISSUE = "lymph node"                                # LIMIT protocol prefix: "lymph node tissue, <class name>"
assert list(C16_CLASSES) == ["normal", "tumor"], "CAMELYON16 classes must be ordered normal, tumor (AUC on p(tumor))"


def label_of(project):
    p = str(project).replace("TCGA-", "").upper()
    return "COLORECTAL" if p in ("COAD", "READ") else p


def k_name(k):
    return "mean" if k == 0 else f"top{k}"


def build_tasks(projects, pancancer_min=10, tasks=TCGA_TASKS):
    """{task: [labels]} restricted to labels present in `projects` (TCGA projects of the evaluated slides)."""
    counts = {}
    for p in projects:
        counts[label_of(p)] = counts.get(label_of(p), 0) + 1
    out = {}
    for t in tasks:
        if t == "pancancer":
            labs = sorted(l for l, n in counts.items() if n >= pancancer_min and l in PROJECT_CLASSES)
        else:
            labs = [l for l in SUBTYPE_TASKS[t] if counts.get(l, 0) > 0]
        if len(labs) >= 2:
            out[t] = labs
    return out


# ----------------------------------------------------------------------------- class embeddings
def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.no_grad()
def conch_classifier(model, encoder, classnames, templates=TEMPLATES, prompt_cache=None):
    """CONCH zero_shot_classifier. classnames {label: [synonyms]} -> (labels, W [D, C]): per-prompt normalised
    projected text embeddings, averaged over synonyms x templates, renormalised."""
    from train_projection import encode_prompts
    device = _model_device(model)
    labels, W = list(classnames), []
    for lab in labels:
        prompts = [t.format(c) for c in classnames[lab] for t in templates]
        if prompt_cache is not None:
            prompt_cache[lab] = prompts
        z = F.normalize(model.encode_text(encode_prompts(encoder, prompts).to(device)).float(), dim=-1)
        W.append(F.normalize(z.mean(0), dim=-1))
    return labels, torch.stack(W, dim=1)


@torch.no_grad()
def limit_queries(limit_model, encoder, classnames, tissue, templates=TEMPLATES, prefix=True, prompt_cache=None):
    """LIMIT class queries (labels, Q [C, D]) in the patch space, unnormalised: direction = mean of the
    normalised prompt embeddings, norm = their mean norm (Eq. 1 uses the raw dot product with the query)."""
    from train_projection import encode_prompts
    device = _model_device(limit_model)
    labels, Q = list(classnames), []
    for lab in labels:
        names = [f"{tissue[lab]} tissue, {c}" if prefix and tissue.get(lab) else c for c in classnames[lab]]
        prompts = [t.format(c) for c in names for t in templates]
        if prompt_cache is not None:
            prompt_cache[f"limit:{lab}"] = prompts
        r = limit_model.encode_text(encode_prompts(encoder, prompts).to(device)).float()
        Q.append(F.normalize(F.normalize(r, dim=-1).mean(0), dim=-1) * r.norm(dim=-1).mean())
    return labels, torch.stack(Q)


# ----------------------------------------------------------------------------- slide scoring
@torch.no_grad()
def topj_pool(logits, ks=DEFAULT_KS):
    """CONCH topj_pooling: logits [N, C] -> [len(ks), C], mean of the top-j patch logits per class (k=0: all)."""
    pos = [k for k in ks if k > 0]
    maxj = min(max(pos or [1]), logits.shape[0])
    top = logits.topk(maxj, dim=0).values
    return torch.stack([logits.mean(0) if k == 0 else top[:min(k, maxj)].mean(0) for k in ks])


@torch.no_grad()
def mizero_logits(model, patches, W, ks=DEFAULT_KS):
    """patches [N, D_img] -> pooled slide logits [len(ks), C] (cosine scale, like CONCH before softmax)."""
    z = model.encode_image(patches.float())
    return topj_pool(z.float() @ W.float(), ks)


@torch.no_grad()
def limit_logits(limit_model, patches, Q):
    """LIMIT Eq. 5: cos(h_W(c_k), c_k) for every class query, h_W(c_k) = query-guided attention over all patches."""
    p = patches.float()[None]
    mask = torch.ones(p.shape[:2], dtype=torch.bool, device=p.device)
    h = limit_model.slide_embeddings(Q, p, mask)[:, 0]                       # [C, D], normalised
    return (h * F.normalize(Q, dim=-1)).sum(-1)


def logit_scale_of(model):
    if hasattr(model, "scale"):
        return float(model.scale())
    if hasattr(model, "logit_scale"):
        return float(model.logit_scale.exp())
    return 1.0


# ----------------------------------------------------------------------------- metrics
def conch_metrics(y, logits, scale, n_classes):
    """run_mizero's metrics for one pooling: y [S] class indices, logits [S, C]."""
    from sklearn.metrics import (balanced_accuracy_score, classification_report, cohen_kappa_score,
                                 confusion_matrix, roc_auc_score)
    y = np.asarray(y)
    logits = np.asarray(logits, dtype=np.float64)
    pred = logits.argmax(1)
    probs = torch.softmax(torch.from_numpy(logits) * scale, dim=1).numpy()
    rep = classification_report(y, pred, output_dict=True, zero_division=0)
    try:
        auc = roc_auc_score(y, probs[:, 1]) if probs.shape[1] == 2 else \
            roc_auc_score(y, probs, multi_class="ovo", average="macro")
    except ValueError:
        auc = float("nan")
    m = {"acc": float((pred == y).mean()), "bacc": float(balanced_accuracy_score(y, pred)),
         "kappa": float(cohen_kappa_score(y, pred)),
         "weighted_kappa": float(cohen_kappa_score(y, pred, weights="quadratic")),
         "roc_auc": float(auc), "weighted_f1": float(rep["weighted avg"]["f1-score"]),
         "n": int(len(y))}
    m["balanced_acc"] = m["bacc"]                                    # name used by the training logs
    m["confusion"] = confusion_matrix(y, pred, labels=range(n_classes)).tolist()
    return m, pred


def _evaluate(task, labs, y_lab, P, L, cols, ks, scale, limit_scale, out_dir, slide_ids=None, verbose=True):
    """Metrics of one task for every pooling (+ LIMIT). P [S, len(ks), all labels], L [S, all labels] or None."""
    y = np.array([labs.index(l) for l in y_lab])
    poolings = [(k_name(k), P[:, ki][:, cols], scale) for ki, k in enumerate(ks)]
    if L is not None:
        poolings.append(("limit", L[:, cols], limit_scale))
    results, preds = {}, {}
    for name, logits, sc in poolings:
        m, pred = conch_metrics(y, logits.numpy(), sc, len(labs))
        m["per_class_recall"] = {labs[c]: float((pred[y == c] == c).mean()) for c in range(len(labs)) if (y == c).any()}
        m["n_per_class"] = {labs[c]: int((y == c).sum()) for c in range(len(labs))}
        results[f"{task}/{name}"] = m
        preds[name] = pred
    if out_dir is not None:
        out_dir = Path(out_dir)
        with open(out_dir / f"metrics_{task}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pooling"] + list(METRICS) + ["n"])
            for name, _, _ in poolings:
                r = results[f"{task}/{name}"]
                w.writerow([name] + [f"{r[k]:.4f}" for k in METRICS] + [r["n"]])
        for name, _, _ in poolings:
            with open(out_dir / f"confusion_{task}_{name}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["true\\pred"] + labs)
                for lab, row in zip(labs, results[f"{task}/{name}"]["confusion"]):
                    w.writerow([lab] + row)
        if slide_ids is not None:
            with open(out_dir / f"predictions_{task}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["slide_id", "label"] + [f"pred_{n}" for n, _, _ in poolings])
                for i, s in enumerate(slide_ids):
                    w.writerow([s, y_lab[i]] + [labs[preds[n][i]] for n, _, _ in poolings])
    if verbose:
        names = [n for n, _, _ in poolings]
        auc_names = [n for n in ("top10", "limit") if n in names] or names[:1]
        print(f"  slide-zs {task:14s} n={len(y):5d} ({len(labs)} classes)  bacc "
              + "  ".join(f"{n} {results[f'{task}/{n}']['bacc']:.4f}" for n in names)
              + "  | AUC " + "  ".join(f"{n} {results[f'{task}/{n}']['roc_auc']:.4f}" for n in auc_names), flush=True)
    return results


def _score_slides(model, slides, W, ks, limit_model=None, Q=None, keep=None):
    """slides: iterable of (key, patches). Returns keys, P [S, len(ks), C], L [S, C] or None."""
    device = _model_device(model)
    keys, P, L = [], [], []
    for key, patches in slides:
        if len(patches) == 0 or (keep is not None and not keep(key)):
            continue
        x = patches.to(device, non_blocking=True)
        P.append(mizero_logits(model, x, W, ks).cpu())
        if limit_model is not None:
            L.append(limit_logits(limit_model, x, Q).cpu())
        keys.append(key)
    if not keys:
        return keys, None, None
    return keys, torch.stack(P), (torch.stack(L) if L else None)


def _add_means(results, ks, with_limit):
    for name in [k_name(k) for k in ks] + (["limit"] if with_limit else []):
        v = [r["bacc"] for n, r in results.items() if isinstance(r, dict) and n.endswith("/" + name)]
        if v:
            results[f"mean_{name}"] = float(np.mean(v))
    return results


# ----------------------------------------------------------------------------- TCGA
@torch.no_grad()
def slide_zero_shot(model, encoder, slides, projects, device, ks=DEFAULT_KS, pancancer_min=10,
                    out_dir=None, prompt_cache=None, tasks=TCGA_TASKS, verbose=True,
                    limit_model=None, limit_prefix=True):
    """TCGA. slides: iterable of (index, patches [N, D] tensor) with projects[index] = its TCGA project.
    Returns {"<task>/<topk|limit>": {metrics}} (+ "mean_<pooling>" over tasks, balanced accuracy)."""
    model.eval()
    if limit_model is not None:
        limit_model.eval()
    labels, W = conch_classifier(model, encoder, PROJECT_CLASSES, prompt_cache=prompt_cache)   # all known classes
    Q = None
    if limit_model is not None:
        _, Q = limit_queries(limit_model, encoder, PROJECT_CLASSES, PROJECT_TISSUE, prefix=limit_prefix,
                             prompt_cache=prompt_cache)
    col = {l: i for i, l in enumerate(labels)}
    keys, P, L = _score_slides(model, slides, W, ks, limit_model, Q, keep=lambda i: label_of(projects[i]) in col)
    y_lab = np.array([label_of(projects[i]) for i in keys])
    task_labels = build_tasks(y_lab, pancancer_min, tasks)
    if not task_labels:
        if verbose:
            print("  slide zero-shot: no task has >= 2 classes among these slides, skipping")
        return {}
    if prompt_cache is not None:
        used = {l for labs in task_labels.values() for l in labs}
        for l in list(prompt_cache):
            if l.replace("limit:", "") not in used:
                del prompt_cache[l]
    results = {}
    scale = logit_scale_of(model)
    limit_scale = 1.0 / limit_model.nce_temperature if limit_model is not None else None
    for task, labs in task_labels.items():
        keep = np.isin(y_lab, labs)
        sel = torch.from_numpy(keep)
        results.update(_evaluate(task, labs, list(y_lab[keep]), P[sel], L[sel] if L is not None else None,
                                 [col[l] for l in labs], ks, scale, limit_scale, out_dir, verbose=verbose))
    return _add_means(results, ks, L is not None)


# ----------------------------------------------------------------------------- BRACS
@torch.no_grad()
def bracs_zero_shot(model, encoder, bracs, ks=DEFAULT_KS, out_dir=None, tasks=BRACS_TASKS, prompt_cache=None,
                    limit_model=None, limit_prefix=True, verbose=True):
    """BRACS WSIs (bracs_wsi.BracsWSI). Returns {"<3class|7class>/<topk|limit>": {metrics}}."""
    model.eval()
    if limit_model is not None:
        limit_model.eval()
    classnames = {lab: syn for t in tasks for lab, syn in BRACS_CLASSES[t].items()}
    labels, W = conch_classifier(model, encoder, classnames, prompt_cache=prompt_cache)
    Q = None
    if limit_model is not None:
        _, Q = limit_queries(limit_model, encoder, classnames, {l: "breast" for l in classnames},
                             prefix=limit_prefix, prompt_cache=prompt_cache)
    col = {l: i for i, l in enumerate(labels)}
    keys, P, L = _score_slides(model, bracs, W, ks, limit_model, Q)
    if not keys:
        return {}
    by_id = dict(zip(bracs.slide_ids, range(len(bracs))))
    scale = logit_scale_of(model)
    limit_scale = 1.0 / limit_model.nce_temperature if limit_model is not None else None
    results = {}
    for task in tasks:
        y_all = bracs.labels(task)
        y_lab = [y_all[by_id[s]] for s in keys]
        labs = list(BRACS_CLASSES[task])
        results.update(_evaluate(f"bracs_{task}", labs, y_lab, P, L, [col[l] for l in labs], ks, scale,
                                 limit_scale, out_dir, slide_ids=keys, verbose=verbose))
    return {k.replace("bracs_", "", 1): v for k, v in results.items()}


# ----------------------------------------------------------------------------- CAMELYON16
def _record_sizes(items, sizes):
    for key, x in items:
        sizes[key] = int(len(x))
        yield key, x


@torch.no_grad()
def camelyon16_zero_shot(model, encoder, c16, ks=DEFAULT_KS, out_dir=None, tasks=C16_DEFAULT_TASKS, prompt_cache=None,
                         limit_model=None, limit_prefix=True, verbose=True):
    """CAMELYON16 WSIs (camelyon16_wsi.Camelyon16WSI), binary normal / tumor, every slide scored once.
    Returns {"<task>/<topk|limit>": {metrics}} for task in tumor / macro / micro / itc (macro / micro / itc = the normal
    slides + the tumor slides of that lesion stage; a task with a single class present is skipped). With out_dir, also
    scores.csv: per slide the pooled margin cos(tumor) - cos(normal) of every pooling (the AUC of a margin column
    equals the reported AUC: p(tumor) is a monotone function of it), its label, lesion stage, tumour area and size."""
    model.eval()
    if limit_model is not None:
        limit_model.eval()
    labs = list(C16_CLASSES)                                               # ["normal", "tumor"]
    labels, W = conch_classifier(model, encoder, C16_CLASSES, prompt_cache=prompt_cache)
    Q = None
    if limit_model is not None:
        _, Q = limit_queries(limit_model, encoder, C16_CLASSES, {l: C16_TISSUE for l in labs}, prefix=limit_prefix,
                             prompt_cache=prompt_cache)
    sizes = {}
    keys, P, L = _score_slides(model, _record_sizes(c16, sizes), W, ks, limit_model, Q)
    if not keys:
        return {}
    cols = [labels.index(l) for l in labs]
    scale = logit_scale_of(model)
    limit_scale = 1.0 / limit_model.nce_temperature if limit_model is not None else None
    results = {}
    for task in tasks:
        idx = [i for i, s in enumerate(keys) if c16.in_task(s, task)]
        y_lab = [c16.meta[keys[i]]["label"] for i in idx]
        if len(set(y_lab)) < 2:
            if verbose:
                print(f"  slide-zs c16_{task:10s} {len(idx)} slides with a single class: skipped", flush=True)
            continue
        sel = torch.tensor(idx, dtype=torch.long)
        results.update(_evaluate(f"c16_{task}", labs, y_lab, P[sel], L[sel] if L is not None else None, cols, ks,
                                 scale, limit_scale, out_dir, slide_ids=[keys[i] for i in idx], verbose=verbose))
    if out_dir is not None:
        names = [k_name(k) for k in ks]
        margin = (P[:, :, cols[1]] - P[:, :, cols[0]]).numpy()                # [S, len(ks)]
        lmargin = (L[:, cols[1]] - L[:, cols[0]]).numpy() if L is not None else None
        with open(Path(out_dir) / "scores.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["slide_id", "split", "label", "stage", "tumor_area_pct", "max_lesion_diam_mm", "n_lesions",
                        "n_patches"] + [f"margin_{n}" for n in names] + (["margin_limit"] if L is not None else []))
            def num(v):
                return "" if v != v else (int(v) if float(v).is_integer() else v)          # NaN -> empty

            for i, s in enumerate(keys):
                m = c16.meta[s]
                w.writerow([s, m["split"] or "", m["label"], m["stage"], num(m["tumor_area_pct"]),
                            num(m["max_lesion_diam_mm"]), num(m["n_lesions"]), sizes.get(s, "")]
                           + [f"{v:.6g}" for v in margin[i]]
                           + ([f"{lmargin[i]:.6g}"] if lmargin is not None else []))
    return {k.replace("c16_", "", 1): v for k, v in results.items()}


# ----------------------------------------------------------------------------- flat views / summaries
def flat(results, prefix="slide_zs_"):
    """{'<prefix><task>_<pooling>': balanced accuracy, '<prefix>mean_<pooling>': ...} for logs / summaries."""
    out = {}
    for n, r in results.items():
        out[prefix + n.replace("/", "_")] = r["bacc"] if isinstance(r, dict) else r
    return out


def flat_wsi(results, prefix):
    """External WSI cohort: balanced accuracy and ROC AUC, <prefix><task>_<pooling> and <prefix><task>_<pooling>_auc."""
    out = {}
    for n, r in results.items():
        if isinstance(r, dict):
            out[prefix + n.replace("/", "_")] = r["bacc"]
            out[prefix + n.replace("/", "_") + "_auc"] = r["roc_auc"]
    return out


def flat_bracs(results):
    """BRACS balanced accuracy and ROC AUC: bracs_zs_<task>_<pooling>, bracs_zs_<task>_<pooling>_auc."""
    return flat_wsi(results, "bracs_zs_")


def flat_c16(results):
    """CAMELYON16 balanced accuracy and ROC AUC: c16_zs_<task>_<pooling>, c16_zs_<task>_<pooling>_auc."""
    return flat_wsi(results, "c16_zs_")


def poolings(ks=DEFAULT_KS, limit=False):
    return [k_name(k) for k in ks] + (["limit"] if limit else [])


def summary_columns(prefix="", ks=DEFAULT_KS, limit=False, tasks=TCGA_TASKS):
    return [f"slide_zs_{prefix}{t}_{p}" for t in list(tasks) + ["mean"] for p in poolings(ks, limit)]


def _wsi_columns(prefix, tasks, ks, limit, auc):
    cols = []
    for t in tasks:
        for p in poolings(ks, limit):
            cols += [f"{prefix}{t}_{p}"] + ([f"{prefix}{t}_{p}_auc"] if auc else [])
    return cols


def bracs_summary_columns(ks=DEFAULT_KS, limit=False, tasks=BRACS_TASKS, auc=True):
    return _wsi_columns("bracs_zs_", tasks, ks, limit, auc)


def c16_summary_columns(ks=DEFAULT_KS, limit=False, tasks=C16_DEFAULT_TASKS, auc=True):
    """Fixed columns across runs: the default tasks plus any extra task asked for, in C16_TASKS order."""
    tasks = [t for t in C16_TASKS if t in C16_DEFAULT_TASKS or t in tasks]
    return _wsi_columns("c16_zs_", tasks, ks, limit, auc)


def add_bracs_args(p):
    """BRACS zero-shot options shared by the training scripts and this CLI."""
    g = p.add_argument_group("BRACS WSI zero-shot")
    g.add_argument("--bracs-features-dir", default=None, help="UNI2-h bags of the BRACS WSIs (TRIDENT .h5 or fp16 .npy)")
    g.add_argument("--bracs-labels", default=None, help="CSV slide_id,label,split (e.g. train_abmil_bracs.py labels.csv)")
    g.add_argument("--bracs-wsi-root", default=None, help="BRACS_WSI folder (official layout) instead of --bracs-labels")
    g.add_argument("--bracs-split", choices=["test", "val", "train", "all"], default="test")
    g.add_argument("--bracs-tasks", default="3class,7class")
    g.add_argument("--limit-prefix", choices=["tissue", "none"], default="tissue",
                   help="LIMIT protocol (BRACS and CAMELYON16): prepend '<tissue> tissue, ' to class names (paper) or not")
    return g


def add_c16_args(p):
    """CAMELYON16 zero-shot options shared by the training scripts and this CLI."""
    g = p.add_argument_group("CAMELYON16 WSI zero-shot")
    g.add_argument("--c16-features-dir", default=None,
                   help="UNI2-h bags of the CAMELYON16 WSIs (fp16 .npy from stage_bags.py, or TRIDENT .h5)")
    g.add_argument("--c16-labels", default=None,
                   help="annotation CSV: WSI, GT (Normal/Tumor)[, lesion_stage, tumor_area_pct, ...], "
                        "e.g. $SCRATCH/camelyon16/CAMELYON16.csv")
    g.add_argument("--c16-split", choices=["all", "train", "test"], default="all",
                   help="all = the 399 slides (zero-shot uses no training data; default); test = official 129")
    g.add_argument("--c16-slide-list", default=None,
                   help="restrict to these slides (one id per line, or a CSV with slide_id / WSI), e.g. the held-out "
                        "slides of a few-shot seed")
    g.add_argument("--c16-tasks", default=",".join(C16_DEFAULT_TASKS),
                   help=f"subset of {','.join(C16_TASKS)}: tumor = every slide; macro / micro / itc = normal slides + "
                        f"the tumor slides of that lesion stage")
    g.add_argument("--c16-no-cache", action="store_true",
                   help="read the bags from disk at every evaluation instead of caching them in RAM "
                        "(the 399 slides take ~20 GB fp16)")
    g.add_argument("--c16-workers", type=int, default=8, help="threads reading the bags into the RAM cache")
    return g


def load_bracs(args, cache=True):
    """BracsWSI from the --bracs-* arguments (None when --bracs-features-dir is not given)."""
    if not getattr(args, "bracs_features_dir", None):
        return None
    if not (args.bracs_labels or args.bracs_wsi_root):
        raise SystemExit("--bracs-features-dir needs --bracs-labels or --bracs-wsi-root")
    from bracs_wsi import BracsWSI
    ds = BracsWSI(args.bracs_features_dir, labels=args.bracs_labels or None,
                  wsi_root=None if args.bracs_labels else args.bracs_wsi_root, split=args.bracs_split)
    if len(ds) == 0:
        raise SystemExit("no BRACS slide with both a label and a feature file")
    return ds.load() if cache else ds


def bracs_tasks_of(args):
    tasks = tuple(t.strip() for t in args.bracs_tasks.split(",") if t.strip())
    bad = [t for t in tasks if t not in BRACS_TASKS]
    if bad:
        raise SystemExit(f"unknown --bracs-tasks {bad}; choose from {BRACS_TASKS}")
    return tasks


def load_c16(args, cache=True):
    """Camelyon16WSI from the --c16-* arguments (None when --c16-features-dir is not given); bags cached in RAM
    unless --c16-no-cache."""
    if not getattr(args, "c16_features_dir", None):
        return None
    if not getattr(args, "c16_labels", None):
        raise SystemExit("--c16-features-dir needs --c16-labels (annotation CSV, e.g. $SCRATCH/camelyon16/CAMELYON16.csv)")
    from camelyon16_wsi import Camelyon16WSI
    ds = Camelyon16WSI(args.c16_features_dir, args.c16_labels, split=getattr(args, "c16_split", "all"),
                       slide_list=getattr(args, "c16_slide_list", None))
    if len(ds) == 0:
        raise SystemExit("no CAMELYON16 slide with both a label and a feature file")
    for t in c16_tasks_of(args):
        n0, n1 = ds.task_counts(t)
        print(f"[c16] task {t}: {n0} normal + {n1} tumor slides", flush=True)
    if cache and not getattr(args, "c16_no_cache", False):
        ds.load(workers=getattr(args, "c16_workers", 8))
    return ds


def c16_tasks_of(args):
    tasks = tuple(t.strip().lower() for t in getattr(args, "c16_tasks", ",".join(C16_DEFAULT_TASKS)).split(",")
                  if t.strip())
    bad = [t for t in tasks if t not in C16_TASKS]
    if bad:
        raise SystemExit(f"unknown --c16-tasks {bad}; choose from {C16_TASKS}")
    return tasks


# ----------------------------------------------------------------------------- external WSI cohorts (trainers)
# Every training script monitors the same external whole-slide cohorts through these five functions, so a new cohort
# is added here once. Monitoring only: never used for model selection.
WSI_EVAL = {"bracs": bracs_zero_shot, "c16": camelyon16_zero_shot}
WSI_PREFIXES = ("bracs_zs_", "c16_zs_")          # flat keys / summary columns of each cohort


def add_wsi_args(p):
    """Options of every external WSI cohort (BRACS, CAMELYON16)."""
    add_bracs_args(p)
    add_c16_args(p)


def wsi_requested(args):
    """Was any external WSI cohort asked for (then the trainers need --txt-model to encode the prompts)?"""
    return bool(getattr(args, "bracs_features_dir", None) or getattr(args, "c16_features_dir", None))


def load_wsi_cohorts(args, cache=True):
    """{name: (dataset, tasks)} for the cohorts given on the command line ('bracs', 'c16'); {} when none. Task names
    are checked even when a cohort is not loaded (they also fix the summary columns)."""
    bracs_tasks, c16_tasks = bracs_tasks_of(args), c16_tasks_of(args)
    cohorts = {}
    bracs = load_bracs(args, cache)
    if bracs is not None:
        cohorts["bracs"] = (bracs, bracs_tasks)
    c16 = load_c16(args, cache)
    if c16 is not None:
        cohorts["c16"] = (c16, c16_tasks)
    return cohorts


def wsi_zero_shot(cohorts, model, encoder, ks, run_dir, subdir, limit_model=None, limit_prefix=True, verbose=True):
    """Zero-shot on every cohort of load_wsi_cohorts(): outputs in <run_dir>/<name>_zs/<subdir>/ (metrics, confusions,
    predictions, results.json, prompts.json; CAMELYON16 also scores.csv). Returns the flat dict
    {'<name>_zs_<task>_<pooling>[_auc]': value} (BRACS keys and folders unchanged from bracs_zero_shot)."""
    out = {}
    for name, (ds, tasks) in cohorts.items():
        d = Path(run_dir) / f"{name}_zs" / str(subdir)
        d.mkdir(parents=True, exist_ok=True)
        prompts = {}
        res = WSI_EVAL[name](model, encoder, ds, ks, d, tasks, prompts, limit_model=limit_model,
                             limit_prefix=limit_prefix, verbose=verbose)
        (d / "results.json").write_text(json.dumps(res, indent=2))
        (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
        out.update(flat_wsi(res, f"{name}_zs_"))
    return out


def wsi_by_cohort(flat_results):
    """{'bracs_zs': {...}, 'c16_zs': {...}} view of a wsi_zero_shot() result, for results.json."""
    return {p.rstrip("_"): {k: v for k, v in flat_results.items() if k.startswith(p)} for p in WSI_PREFIXES}


def wsi_summary_columns(args, ks=DEFAULT_KS, limit=False):
    """Fixed summary columns of every cohort (written whether or not the cohort was evaluated in this run)."""
    return bracs_summary_columns(ks, limit, bracs_tasks_of(args)) + c16_summary_columns(ks, limit, c16_tasks_of(args))


def evaluate_split(model, encoder, ds, device, num_workers=4, ks=DEFAULT_KS, pancancer_min=10, out_dir=None,
                   max_patches=0, prefix="", tasks=TCGA_TASKS, verbose=True, limit_model=None, limit_prefix=True):
    """Slide zero-shot on every slide of a TCGABags split (all patches unless max_patches; restored afterwards).
    Returns (results, flat dict 'slide_zs_<prefix><task>_<pooling>' -> balanced accuracy)."""
    from torch.utils.data import DataLoader, Subset

    from tcga_bags import collate_bags
    keep = [i for i in range(len(ds)) if label_of(ds.projects[i]) in PROJECT_CLASSES]
    if not keep:
        return {}, {}
    old, ds.max_patches = ds.max_patches, (max_patches or None)
    prompts = {}
    try:
        dl = DataLoader(Subset(ds, keep), batch_size=1, num_workers=num_workers, collate_fn=collate_bags)
        slides = ((int(idx[0]), patches[0][mask[0]]) for patches, mask, _, idx in dl)
        res = slide_zero_shot(model, encoder, slides, ds.projects, device, ks, pancancer_min, out_dir, prompts,
                              tasks, verbose, limit_model=limit_model, limit_prefix=limit_prefix)
    finally:
        ds.max_patches = old
    if out_dir is not None:
        Path(out_dir, "prompts.json").write_text(json.dumps(prompts, indent=1))
    return res, flat(res, f"slide_zs_{prefix}")


# ----------------------------------------------------------------------------- checkpoints
def load_models(ckpt_path, device):
    """(projection model, LIMIT model or None, checkpoint dict). Accepts a project='text' train_projection-format
    checkpoint, or a train_limit / train_limit_mix full model_best.pt (-> both), or a LIMIT *_projection.pt with
    its full model next to it."""
    from projection import ProjectionModel
    ckpt_path = Path(ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu")
    limit = None
    cfg = ck.get("model_cfg", {})
    full = ckpt_path
    if "attn_temperature" not in cfg and ckpt_path.name.endswith("_projection.pt"):
        sib = ckpt_path.with_name(ckpt_path.name[:-len("_projection.pt")] + ".pt")
        if sib.exists():
            c2 = torch.load(sib, map_location="cpu")
            if "attn_temperature" in c2.get("model_cfg", {}):
                full, cfg_l, sd_l = sib, c2["model_cfg"], c2["state_dict"]
                limit = (cfg_l, sd_l)
    elif "attn_temperature" in cfg:
        limit = (cfg, ck["state_dict"])
    limit_model = None
    if limit is not None:
        from train_limit import LimitModel
        cfg_l, sd_l = limit
        limit_model = LimitModel(**cfg_l).to(device).eval()
        limit_model.load_state_dict(sd_l)
        print(f"LIMIT model from {full}: tau_attn {cfg_l['attn_temperature']:.4g} ({cfg_l.get('attn_score', 'dot')}), "
              f"tau_nce {cfg_l['nce_temperature']}")
        if "attn_temperature" in cfg:                      # full LIMIT checkpoint given: derive the projection
            sd, pcfg = limit_model.projection_checkpoint(cfg_l["img_dim"], cfg_l["txt_dim"], cfg_l)
            pm = ProjectionModel(**pcfg).to(device).eval()
            pm.load_state_dict(sd)
            return pm, limit_model, ck
    if "model_cfg" not in ck or "image" in ck["model_cfg"] or ck["model_cfg"].get("project") != "text":
        raise SystemExit(f"{ckpt_path} is neither a project='text' train_projection-format checkpoint nor a "
                         f"train_limit model (for train_slide_text runs use the *_projection.pt file)")
    pm = ProjectionModel(**ck["model_cfg"]).to(device).eval()
    pm.load_state_dict(ck["state_dict"])
    return pm, limit_model, ck


def main():
    from tcga_bags import TCGABags
    from train_projection import append_summary, load_text_encoder
    from train_slide_text import unique_dir

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="train_projection-format checkpoint, or a LIMIT run's model_best.pt")
    p.add_argument("--txt-model", required=True, help="local sentence-transformers folder (same encoder as training)")
    g = p.add_argument_group("TCGA zero-shot (skipped without --features-dir / --txt-feats)")
    g.add_argument("--features-dir", default=None, help="fp16 .npy bags (stage_bags.py) or TRIDENT .h5 folder")
    g.add_argument("--txt-feats", default=None, help="tcga_reports_<model>.pt (slide ids, projects, split keys)")
    g.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    g.add_argument("--val-frac", type=float, default=0.1)
    g.add_argument("--test-frac", type=float, default=0.1)
    g.add_argument("--tasks", default="lung,kidney,brain,pancancer")
    g.add_argument("--pancancer-min", type=int, default=10, help="min slides of a project to enter pan-cancer")
    g.add_argument("--max-patches", type=int, default=0, help="random patch subset per slide (0 = all)")
    g.add_argument("--num-workers", type=int, default=8)
    add_bracs_args(p)
    add_c16_args(p)
    p.add_argument("--ks", default="1,5,10,50,100", help="top-j pooling (CONCH: 1,5,10,50,100; 0 = mean, extra)")
    p.add_argument("--no-limit-zs", action="store_true", help="LIMIT checkpoint: CONCH protocol only")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--runs-dir", default=None, help="where summary_slide_zs.csv goes (default: parent of the run folder)")
    p.add_argument("--name", default=None)
    args = p.parse_args()
    if bool(args.features_dir) != bool(args.txt_feats):
        p.error("TCGA needs both --features-dir and --txt-feats")
    if not args.features_dir and not args.bracs_features_dir and not args.c16_features_dir:
        p.error("nothing to evaluate: give --features-dir/--txt-feats (TCGA), --bracs-features-dir (BRACS) and/or "
                "--c16-features-dir (CAMELYON16)")
    c16_tasks = c16_tasks_of(args)
    if args.c16_features_dir and not args.c16_labels:
        p.error("--c16-features-dir needs --c16-labels (annotation CSV)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = Path(args.ckpt)
    model, limit_model, ck = load_models(ckpt_path, device)
    if args.no_limit_zs:
        limit_model = None
    txt_model_name = Path(args.txt_model.rstrip("/")).name
    if ck.get("txt_model") and ck["txt_model"] != txt_model_name:
        raise SystemExit(f"checkpoint was trained with {ck['txt_model']}, --txt-model is {txt_model_name}")
    ks = tuple(int(k) for k in args.ks.split(","))
    limit_prefix = args.limit_prefix == "tissue"
    print(f"checkpoint {ckpt_path} (epoch {ck.get('epoch')}); protocols: CONCH top-j {ks}"
          + (f" + LIMIT (prefix {args.limit_prefix})" if limit_model is not None else ""), flush=True)

    out = Path(args.out_dir) if args.out_dir else unique_dir(ckpt_path.parent / f"slide_zs_{datetime.now():%m%d-%H%M}")
    out.mkdir(parents=True, exist_ok=True)
    encoder = load_text_encoder(args.txt_model, device)
    all_res, row = {}, {"run": args.name or ckpt_path.parent.name, "ckpt": ckpt_path.name}

    if args.features_dir:
        tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
        ds = TCGABags(args.features_dir, args.txt_feats, args.split, max_patches=args.max_patches or None,
                      val_frac=args.val_frac, test_frac=args.test_frac)
        if ds.txt_model and ds.txt_model != txt_model_name:
            print(f"note: reports encoded with {ds.txt_model}; only slide ids / projects are used here")
        print(f"TCGA {args.split} split: {len(ds):,} slides", flush=True)
        d = out / "tcga"
        d.mkdir(exist_ok=True)
        res, flat_res = evaluate_split(model, encoder, ds, device, args.num_workers, ks, args.pancancer_min, d,
                                       args.max_patches, tasks=tasks, limit_model=limit_model, limit_prefix=limit_prefix)
        all_res["tcga"] = {"split": args.split, "results": res}
        row.update({"split": args.split, **{k: round(v, 4) for k, v in flat_res.items()}})

    if args.bracs_features_dir:
        bracs = load_bracs(args)
        d = out / "bracs"
        d.mkdir(exist_ok=True)
        prompts = {}
        res = bracs_zero_shot(model, encoder, bracs, ks, d, bracs_tasks_of(args), prompts, limit_model, limit_prefix)
        (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
        all_res["bracs"] = {"split": args.bracs_split, "n": len(bracs), "missing_features": bracs.missing,
                            "results": res}
        row.update({"bracs_split": args.bracs_split, **{k: round(v, 4) for k, v in flat_bracs(res).items()}})

    if args.c16_features_dir:
        c16 = load_c16(args, cache=False)                  # one pass: no need to hold every bag in RAM
        d = out / "c16"
        d.mkdir(exist_ok=True)
        prompts = {}
        res = camelyon16_zero_shot(model, encoder, c16, ks, d, c16_tasks, prompts, limit_model, limit_prefix)
        (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
        c16_split = args.c16_split + (f":{Path(args.c16_slide_list).name}" if args.c16_slide_list else "")
        all_res["c16"] = {"split": c16_split, "n": len(c16), "counts": c16.describe(),
                          "missing_features": c16.missing, "results": res}
        row.update({"c16_split": c16_split, **{k: round(v, 4) for k, v in flat_c16(res).items()}})

    (out / "results.json").write_text(json.dumps({"ckpt": str(ckpt_path), "ks": ks, "protocol": "conch" +
                                                  ("+limit" if limit_model is not None else ""), **all_res}, indent=2))
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    runs_dir = Path(args.runs_dir) if args.runs_dir else ckpt_path.parent.parent
    path = runs_dir / "summary_slide_zs.csv"
    lim = limit_model is not None
    cols = ["run", "ckpt", "split", "bracs_split", "c16_split"] + summary_columns("", ks, lim) \
        + bracs_summary_columns(ks, lim) + c16_summary_columns(ks, lim, c16_tasks)
    append_summary(path, row, cols)
    print(f"\nsaved results to {out}  (summary row appended to {path})")


if __name__ == "__main__":
    main()
