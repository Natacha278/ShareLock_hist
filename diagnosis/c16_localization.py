#!/usr/bin/env python
"""
CAMELYON16 LOCALISATION: does a model's slide-level tumour score come from the tumour?

For every checkpoint and every CAMELYON16 slide, patch-level tumour labels (from the official lesion annotations,
ASAP XML) are compared with the two zero-shot scorings of eval_slide_zeroshot.py:
  LIMIT    attention of the class query "lymph node tissue, <tumour prompt>" over the patches,
           a_i = softmax_i(v_i . q / tau_attn) (the model's own scoring: dot / cos / unitq)
  CONCH    per-patch cosine with the tumour class embedding (what top-k pooling ranks), and the margin
           cos(tumour) - cos(normal)
so that a slide-level AUC can be split into "finds the tumour" vs "scores the slide right for another reason".

CHECKPOINTS (--ckpt, several allowed, compared slide by slide):
  * a LIMIT run's model_best.pt / model_last.pt (train_limit.py, train_limit_mix.py): its own tau_attn;
  * a Phase-1 projection checkpoint (train_projection.py format, project='text'): no attention of its own, so a LIMIT
    model is built from its text MLP with --tau-attn. Pass the tau_attn of the LIMIT run that started from it
    (printed in its log / summary 'tau_attn', e.g. 0.68481 for the small MLP): that is exactly the run's epoch-0
    model, the right baseline. 'auto' = tau giving --attn-target-eff effective patches on C16 (class queries).
--tau-attn takes one value per --ckpt: 'own' (default; a LIMIT checkpoint's tau, 'auto' for a Phase-1 one),
'auto' or a number (overrides a LIMIT checkpoint's tau too).

PATCH LABELS: TRIDENT 'coords' (level-0 top-left pixel, attribute patch_size_level0) of each slide, same row order as
the bags (.h5 'features' or stage_bags.py .npy copies), from --coords-dir (default --c16-features-dir).
tumour fraction of a patch = share of a --subgrid x --subgrid grid of points inside a tumour polygon and outside an
exclusion polygon (CAMELYON16 groups _0/_1 = tumour, _2 = exclusion). Tumour patch: fraction >= --tumor-thr;
normal patch: fraction 0; patches in between (lesion borders) are left out of the patch AUCs. Normal slides have no
XML: every patch is normal. A tumour slide without XML (e.g. test_114 in some releases) gets no localisation metrics.
--label-cache stores the fractions (model independent) for later runs.

METRICS, per tumour slide (per_slide.csv), then summarised per model and lesion stage (summary.csv):
  tumor_share          mean tumour fraction of the slide's patches = attention mass on tumour if attention were uniform
  attn_tumor_mass      sum_i a_i(tumour query) * frac_i: share of the attended tissue that is tumour
  enrichment           attn_tumor_mass / tumor_share (1 = attention ignores the tumour)
  attn_normal_mass     the same for the normal-class query (should stay below tumor_share)
  auc_attn / auc_cos / auc_margin   within-slide tumour-vs-normal patch AUC of the query score q.v (= attention
                       ranking, tau-free), of cos(tumour), of cos(tumour) - cos(normal)
  hit_attn@k, hit_cos@k  is any of the top-k patches (by attention / by cos(tumour)) tumour (fraction > 0)?
  cov_attn@k, cov_cos@k  mean tumour fraction of those top-k patches
  eff_patches          exp(entropy) of the tumour-query attention
and per slide (all slides): margin_limit = LIMIT logit(tumour) - logit(normal), margin_top<k> = CONCH top-k pooled
cos margin. The summary adds, per lesion stage, the slide-level AUC of those margins (stage tumour slides vs every
normal slide) and their Spearman correlation with tumor_share, and one 'patches_pooled' row per model: the
patch-level AUC over every slide (normal slides included; --pool-per-slide random patches per slide).
top_patches.csv: coordinates of the --top-export best patches by attention and by cos(tumour) of every slide (normal
slides too: false positives), to look at in the WSI.

READING IT: slide AUC high with enrichment ~1 and auc_attn ~0.5 = the slide score does not come from the lesion
(tissue composition, artefacts, site); enrichment >> 1 for macro but ~1 for micro / itc = only large lesions found;
auc_cos high but auc_attn low = the trained text queries lost what the CONCH cosine still ranks.

  python diagnosis/c16_localization.py --txt-model $TXT_MODEL \
      --ckpt $P1_SMALL/model_best.pt $RUNS/L1_organ_model_1207-1555/model_best.pt $RUNS/L2_site_model_1207-1611/model_best.pt \
      --names phase1_small L1_small L2_small --tau-attn 0.68481 own own \
      --c16-features-dir $SCRATCH/c16_bags_fp16 --coords-dir $C16_TRIDENT/features_uni_v2 \
      --c16-labels $SCRATCH/camelyon16/CAMELYON16.csv --annotations-dir $SCRATCH/camelyon16/annotations \
      --label-cache $SCRATCH/camelyon16/patch_tumor_frac.pt --out-dir $RUNS/c16_loc_small
"""
import argparse
import csv
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "slide_training")]

from camelyon16_wsi import Camelyon16WSI, norm_id  # noqa: E402
from eval_slide_zeroshot import C16_CLASSES, C16_TISSUE, conch_classifier, limit_queries, load_models  # noqa: E402

EXCLUSION_GROUPS = {"_2", "exclusion", "non-tumor", "non_tumor", "normal"}


# ============================================================================ annotations / patch labels
def read_asap_xml(path):
    """ASAP XML -> (tumour polygons, exclusion polygons), each a list of [M, 2] level-0 pixel arrays (x, y)."""
    root = ET.parse(path).getroot()
    tumor, excl = [], []
    for ann in root.iter("Annotation"):
        group = (ann.get("PartOfGroup") or ann.get("Name") or "").strip().lower()
        pts = []
        for c in ann.iter("Coordinate"):
            pts.append((float(c.get("Order", len(pts))), float(c.get("X").replace(",", ".")),
                        float(c.get("Y").replace(",", "."))))
        if len(pts) < 3:
            continue
        poly = np.array([p[1:] for p in sorted(pts)], dtype=np.float64)
        (excl if group in EXCLUSION_GROUPS else tumor).append(poly)
    return tumor, excl


def index_files(folder, suffixes):
    """{normalised slide id: path} of the files in `folder` (recursive) ending with one of `suffixes`."""
    out = {}
    if not folder:
        return out
    for p in Path(folder).rglob("*"):
        name = p.name.lower()
        for suf in suffixes:
            if name.endswith(suf):
                out.setdefault(norm_id(p.name[:-len(suf)]), p)
                break
    return out


def read_coords(path):
    """TRIDENT coords -> (level-0 top-left pixels [N, 2] int64, patch size in level-0 pixels)."""
    import h5py
    with h5py.File(path, "r") as f:
        d = f["coords"]
        c = np.asarray(d[:]).reshape(-1, 2).astype(np.int64)
        size = next((float(d.attrs[k]) for k in ("patch_size_level0", "patch_size_lv0") if k in d.attrs), None)
    if size is None:                                     # smallest grid step (no overlap assumed)
        steps = np.concatenate([np.diff(np.unique(c[:, a])) for a in (0, 1)])
        steps = steps[steps > 0]
        size = float(steps.min()) if len(steps) else 256.0
        print(f"  [warn] {Path(path).name}: no patch_size_level0 attribute, patch size taken as the grid step {size:.0f}")
    return c, size


def tumor_fraction(coords, size, tumor, excl, sub=4):
    """Share of a sub x sub grid of points of each patch inside a tumour polygon and outside every exclusion one."""
    from matplotlib.path import Path as MPath
    n = len(coords)
    off = (np.arange(sub) + 0.5) / sub * size
    ox, oy = np.meshgrid(off, off)
    offs = np.stack([ox.ravel(), oy.ravel()], 1)                                  # [sub^2, 2]
    inside = np.zeros((n, sub * sub), dtype=bool)
    c = coords.astype(np.float64)

    def mark(polys, value):
        for poly in polys:
            lo, hi = poly.min(0), poly.max(0)
            cand = np.flatnonzero((c[:, 0] + size >= lo[0]) & (c[:, 0] <= hi[0]) &
                                  (c[:, 1] + size >= lo[1]) & (c[:, 1] <= hi[1]))      # patch box meets polygon box
            if len(cand) == 0:
                continue
            pts = (c[cand, None, :] + offs[None]).reshape(-1, 2)
            hit = MPath(poly).contains_points(pts).reshape(len(cand), -1)
            if value:
                inside[cand] |= hit
            else:
                inside[cand] &= ~hit

    mark(tumor, True)
    mark(excl, False)
    return inside.mean(1).astype(np.float32)


def patch_labels(ds, coords_dir, ann_dir, sub, cache_path):
    """{slide_id: {'frac': float32 [N] or None, 'coords': int64 [N, 2], 'size': float, 'annotated': bool}}."""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        c = torch.load(cache_path, map_location="cpu", weights_only=False)
        if c.get("subgrid") == sub:
            cache = c["slides"]
            print(f"patch labels: {len(cache)} slides from {cache_path}")
        else:
            print(f"patch labels: {cache_path} has subgrid {c.get('subgrid')} != {sub}, recomputed")
    todo = [s for s in ds.slide_ids if s not in cache]
    if todo:
        coords_files = index_files(coords_dir, ("_patches.h5", ".h5"))
        xml_files = index_files(ann_dir, (".xml",))
        print(f"patch labels for {len(todo)} slides: {len(coords_files)} coords files, {len(xml_files)} XML annotations")
        t0 = time.time()
        for k, s in enumerate(todo, 1):
            if s not in coords_files:
                print(f"  [warn] {s}: no coords file in {coords_dir}: skipped")
                continue
            coords, size = read_coords(coords_files[s])
            is_tumor = ds.meta[s]["label"] == "tumor"
            if not is_tumor:
                frac, annotated = np.zeros(len(coords), np.float32), True
            elif s in xml_files:
                tum, exc = read_asap_xml(xml_files[s])
                frac, annotated = tumor_fraction(coords, size, tum, exc, sub), True
            else:
                frac, annotated = None, False
            cache[s] = {"frac": frac, "coords": coords, "size": size, "annotated": annotated}
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} slides ({time.time() - t0:.0f}s)", flush=True)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"subgrid": sub, "slides": cache}, cache_path)
            print(f"  cached to {cache_path}")
    missing = [s for s in ds.slide_ids if ds.meta[s]["label"] == "tumor" and s in cache and not cache[s]["annotated"]]
    if missing:
        print(f"  [warn] {len(missing)} tumour slides without an XML annotation (no localisation metrics): {missing[:5]}")
    return cache


# ============================================================================ models
class Scorer:
    """One checkpoint: CONCH class embeddings W [D, 2] and LIMIT class queries Q [2, D] (normal, tumour)."""

    def __init__(self, name, ckpt, tau_spec, encoder, device, limit_prefix=True):
        from train_limit import LimitModel
        pm, lm, ck = load_models(ckpt, device)
        self.kind = "limit" if lm is not None else "phase1"
        if lm is None:                                   # Phase-1 projection: LIMIT attention from its text MLP
            cfg = ck["model_cfg"]
            lm = LimitModel(img_dim=cfg["img_dim"], txt_dim=cfg["txt_dim"], txt_depth=cfg["depth"],
                            txt_width=cfg["width"], txt_norm=cfg["norm"], txt_dropout=cfg.get("dropout", 0.0),
                            attn_temperature=1.0).to(device).eval()
            lm.txt_proj.load_state_dict(pm.txt_proj.state_dict())
        self.name, self.pm, self.lm, self.device = name, pm, lm, device
        self.tau_spec = "auto" if (tau_spec == "own" and self.kind == "phase1") else tau_spec
        if self.tau_spec not in ("own", "auto"):
            self.lm.attn_temperature = float(self.tau_spec)
        _, self.W = conch_classifier(pm, encoder, C16_CLASSES)                    # [D, 2]
        _, self.Q = limit_queries(lm, encoder, C16_CLASSES, {c: C16_TISSUE for c in C16_CLASSES}, prefix=limit_prefix)

    @property
    def tau(self):
        return float(self.lm.attn_temperature)

    @torch.no_grad()
    def raw_scores(self, x):
        """Query scores q.v [N, 2] (before / tau), with the model's scoring (dot / cos / unitq)."""
        q, k = self.lm._scores(self.Q.float(), x)
        return k @ q.T

    @torch.no_grad()
    def score(self, patches, ks):
        x = patches.to(self.device, non_blocking=True).float()
        cos = F.normalize(self.pm.img_proj(x), dim=-1) @ self.W.float()           # img_proj = identity (project text)
        raw = self.raw_scores(x)
        a = (raw / self.tau).softmax(0)                                         # [N, 2] attention per query
        h = F.normalize(a.T @ x, dim=-1)                                        # [2, D] (limit_logits, Eq. 5)
        limit = (h * F.normalize(self.Q.float(), dim=-1)).sum(-1)
        top = {}
        for k in ks:
            kk = min(k, len(x))
            top[k] = float(cos[:, 1].topk(kk).values.mean() - cos[:, 0].topk(kk).values.mean())
        return {"cos_t": cos[:, 1].cpu().numpy(), "cos_n": cos[:, 0].cpu().numpy(),
                "raw_t": raw[:, 1].cpu().numpy(), "a_t": a[:, 1].cpu().numpy(), "a_n": a[:, 0].cpu().numpy(),
                "margin_limit": float(limit[1] - limit[0]), "margin_top": top}


def calibrate_tau(scorers, ds, target, n_slides, seed):
    """tau_attn of every 'auto' scorer: geometric-mean effective patches = target, class queries, random slides."""
    from train_limit import effective_patches, tau_for_target
    auto = [s for s in scorers if s.tau_spec == "auto"]
    if not auto:
        return
    rng = np.random.default_rng(seed)
    ids = list(rng.choice(ds.slide_ids, size=min(n_slides, len(ds.slide_ids)), replace=False))
    scores = {s.name: [] for s in auto}
    for sid in ids:
        x = ds.get(sid).to(auto[0].device).float()
        for s in auto:
            raw = s.raw_scores(x).float().cpu()
            scores[s.name] += [raw[:, 0], raw[:, 1]]
    for s in auto:
        tau, _ = tau_for_target(scores[s.name], target)
        s.lm.attn_temperature = tau
        g = effective_patches(scores[s.name], tau)
        print(f"  {s.name}: tau_attn auto = {tau:.5g} ({g:.0f} effective patches on {len(ids)} slides)")


# ============================================================================ metrics
def auc(y, s):
    """Binary ROC AUC (Mann-Whitney, ties averaged); nan if one class is absent."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.asarray(s, np.float64))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def slide_metrics(o, frac, thr, ks):
    """Localisation metrics of one annotated tumour slide."""
    pos, neg = frac >= thr, frac == 0
    clean = pos | neg
    share = float(frac.mean())
    m = {"n_tumor_patches": int(pos.sum()), "n_any_tumor": int((frac > 0).sum()), "tumor_share": share,
         "attn_tumor_mass": float((o["a_t"] * frac).sum()), "attn_normal_mass": float((o["a_n"] * frac).sum())}
    m["enrichment"] = m["attn_tumor_mass"] / share if share > 0 else float("nan")
    ent = -(o["a_t"] * np.log(np.clip(o["a_t"], 1e-30, None))).sum()
    m["eff_patches"] = float(np.exp(ent))
    m["auc_attn"] = auc(pos[clean], o["raw_t"][clean])
    m["auc_cos"] = auc(pos[clean], o["cos_t"][clean])
    m["auc_margin"] = auc(pos[clean], (o["cos_t"] - o["cos_n"])[clean])
    for src, s in (("attn", o["raw_t"]), ("cos", o["cos_t"])):
        order = np.argsort(-s)
        for k in ks:
            top = order[:min(k, len(order))]
            m[f"hit_{src}@{k}"] = float((frac[top] > 0).any())
            m[f"cov_{src}@{k}"] = float(frac[top].mean())
    return m


def nanmed(v):
    v = np.asarray([x for x in v if x == x], np.float64)
    return float(np.median(v)) if len(v) else float("nan")


def nanmean(v):
    v = np.asarray([x for x in v if x == x], np.float64)
    return float(v.mean()) if len(v) else float("nan")


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() >= 3 else float("nan")


# ============================================================================ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True, help="LIMIT model_best.pt and / or Phase-1 projection checkpoints")
    p.add_argument("--names", nargs="*", default=None, help="one name per --ckpt (default: run folder name)")
    p.add_argument("--tau-attn", nargs="*", default=None,
                   help="one per --ckpt: own (default) | auto | a number; Phase-1: give the LIMIT run's tau_attn")
    p.add_argument("--txt-model", required=True, help="local sentence-transformers folder (same encoder as training)")
    p.add_argument("--c16-features-dir", required=True, help="CAMELYON16 bags (stage_bags.py .npy or TRIDENT .h5)")
    p.add_argument("--c16-labels", required=True, help="annotation CSV (WSI, GT, lesion_stage, ...)")
    p.add_argument("--c16-split", choices=["all", "train", "test"], default="all")
    p.add_argument("--coords-dir", default=None, help="TRIDENT .h5 with 'coords' (default: --c16-features-dir)")
    p.add_argument("--annotations-dir", required=True, help="folder with the lesion XMLs (searched recursively)")
    p.add_argument("--label-cache", default=None, help="torch file of the patch tumour fractions, written / reused")
    p.add_argument("--subgrid", type=int, default=4, help="points per patch side for the tumour fraction")
    p.add_argument("--tumor-thr", type=float, default=0.5, help="tumour patch: fraction >= this")
    p.add_argument("--ks", default="1,5,10,50", help="top-k for hit / cov (patches) and the CONCH slide margins")
    p.add_argument("--no-limit-prefix", action="store_true", help="LIMIT queries without 'lymph node tissue, '")
    p.add_argument("--attn-target-eff", type=float, default=100.0, help="'auto' tau: effective patches")
    p.add_argument("--calib-slides", type=int, default=50)
    p.add_argument("--pool-per-slide", type=int, default=5000, help="random patches per slide in the pooled patch AUC")
    p.add_argument("--top-export", type=int, default=5, help="best patches per slide written to top_patches.csv")
    p.add_argument("--max-slides", type=int, default=0, help="quick test on the first n slides")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    from train_projection import load_text_encoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    names = args.names or [f"{Path(c).parent.name}/{Path(c).stem}" for c in args.ckpt]
    taus = args.tau_attn or ["own"] * len(args.ckpt)
    if len(taus) == 1 and len(args.ckpt) > 1:
        taus = taus * len(args.ckpt)
    if len(names) != len(args.ckpt) or len(taus) != len(args.ckpt):
        raise SystemExit("--names and --tau-attn need one value per --ckpt")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = Camelyon16WSI(args.c16_features_dir, args.c16_labels, split=args.c16_split)
    if args.max_slides:
        keep = ds.slide_ids[:args.max_slides]
        ds.slide_ids, ds.rows = keep, [ds.meta[s] for s in keep]
    labels = patch_labels(ds, args.coords_dir or args.c16_features_dir, args.annotations_dir, args.subgrid,
                          args.label_cache)

    encoder = load_text_encoder(args.txt_model, device)
    scorers = [Scorer(n, c, t, encoder, device, limit_prefix=not args.no_limit_prefix)
               for n, c, t in zip(names, args.ckpt, taus)]
    del encoder
    calibrate_tau(scorers, ds, args.attn_target_eff, args.calib_slides, args.seed)
    for s in scorers:
        print(f"{s.name}: {s.kind} checkpoint, tau_attn {s.tau:.5g} ({s.lm.attn_score})")

    rows, tops = [], []
    pooled = {s.name: {"y": [], "raw_t": [], "cos_t": [], "margin": []} for s in scorers}
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    ids = [s for s in ds.slide_ids if s in labels]
    for k, sid in enumerate(ids, 1):
        lab, meta = labels[sid], ds.meta[sid]
        x = ds.get(sid)
        if len(x) != len(lab["coords"]):
            print(f"  [warn] {sid}: {len(x)} feature rows but {len(lab['coords'])} coords: skipped")
            continue
        frac = lab["frac"]
        if frac is not None:
            clean = np.flatnonzero((frac >= args.tumor_thr) | (frac == 0))
            pick = clean if len(clean) <= args.pool_per_slide else rng.choice(clean, args.pool_per_slide, replace=False)
        for s in scorers:
            o = s.score(x, ks)
            row = {"model": s.name, "slide_id": sid, "label": meta["label"], "stage": meta["stage"],
                   "split": meta["split"] or "", "tumor_area_pct_csv": meta["tumor_area_pct"],
                   "n_patches": len(x), "margin_limit": o["margin_limit"],
                   **{f"margin_top{kk}": v for kk, v in o["margin_top"].items()}}
            if meta["label"] == "tumor" and frac is not None:
                row.update(slide_metrics(o, frac, args.tumor_thr, ks))
            rows.append(row)
            if frac is not None:
                pl = pooled[s.name]
                pl["y"].append(frac[pick] >= args.tumor_thr)
                pl["raw_t"].append(o["raw_t"][pick])
                pl["cos_t"].append(o["cos_t"][pick])
                pl["margin"].append((o["cos_t"] - o["cos_n"])[pick])
            for src, sc in (("attn", o["raw_t"]), ("cos", o["cos_t"])):
                for r, i in enumerate(np.argsort(-sc)[:args.top_export], 1):
                    tops.append({"model": s.name, "slide_id": sid, "label": meta["label"], "stage": meta["stage"],
                                 "by": src, "rank": r, "x": int(lab["coords"][i, 0]), "y": int(lab["coords"][i, 1]),
                                 "patch_size": lab["size"],
                                 "tumor_frac": "" if frac is None else round(float(frac[i]), 4),
                                 "score": float(sc[i]), "attn_weight": float(o["a_t"][i])})
        if k % 25 == 0 or k == len(ids):
            el = time.time() - t0
            print(f"  {k}/{len(ids)} slides ({el:.0f}s, ETA {el / k * (len(ids) - k):.0f}s)", flush=True)

    write_csv(out / "per_slide.csv", rows)
    write_csv(out / "top_patches.csv", tops)

    # ---------------------------------------------------------------- summary per model x lesion stage
    summary = []
    for s in scorers:
        mine = [r for r in rows if r["model"] == s.name]
        normal = [r for r in mine if r["label"] == "normal"]
        for group in ("all", "macro", "micro", "itc"):
            tum = [r for r in mine if r["label"] == "tumor" and "tumor_share" in r
                   and (group == "all" or r["stage"] == group)]
            if not tum:
                continue
            g = {"model": s.name, "kind": s.kind, "tau_attn": round(s.tau, 5), "group": group, "n_tumor_slides": len(tum),
                 "n_normal_slides": len(normal), "tumor_share_median": nanmed([r["tumor_share"] for r in tum])}
            for key in ("attn_tumor_mass", "attn_normal_mass"):
                g[f"{key}_mean"] = nanmean([r[key] for r in tum])
            for key in ("enrichment", "eff_patches", "auc_attn", "auc_cos", "auc_margin"):
                g[f"{key}_median"] = nanmed([r[key] for r in tum])
            for src in ("attn", "cos"):
                for kk in ks:
                    g[f"hit_{src}@{kk}"] = nanmean([r[f"hit_{src}@{kk}"] for r in tum])
                    g[f"cov_{src}@{kk}"] = nanmean([r[f"cov_{src}@{kk}"] for r in tum])
            ys = [1] * len(tum) + [0] * len(normal)
            for mk in ["margin_limit"] + [f"margin_top{kk}" for kk in ks]:
                g[f"slide_auc_{mk}"] = auc(ys, [r[mk] for r in tum + normal])
                g[f"spearman_{mk}_vs_share"] = spearman([r[mk] for r in tum], [r["tumor_share"] for r in tum])
            summary.append(g)
        pl = pooled[s.name]
        if pl["y"]:
            y = np.concatenate(pl["y"])
            summary.append({"model": s.name, "kind": s.kind, "tau_attn": round(s.tau, 5), "group": "patches_pooled",
                            "n_tumor_slides": int(y.sum()), "n_normal_slides": int((~y).sum()),
                            "auc_attn_median": auc(y, np.concatenate(pl["raw_t"])),
                            "auc_cos_median": auc(y, np.concatenate(pl["cos_t"])),
                            "auc_margin_median": auc(y, np.concatenate(pl["margin"]))})
    write_csv(out / "summary.csv", summary)

    k10 = 10 if 10 in ks else ks[-1]
    print(f"\nlocalisation (tumour slides with an annotation; patches_pooled: n = tumour / normal patches, AUC over all "
          f"slides)\n{'model':24s} {'group':14s} {'n':>5s} {'share':>6s} {'mass':>6s} {'enrich':>6s} {'AUCatt':>6s} "
          f"{'AUCcos':>6s} {'hitA@' + str(k10):>7s} {'hitC@' + str(k10):>7s} {'sAUC_L':>6s} {'sAUC_T':>6s} {'rho_L':>6s}")
    for g in summary:
        f = lambda key: f"{g[key]:6.3f}" if isinstance(g.get(key), float) and g[key] == g[key] else f"{'':>6s}"  # noqa: E731
        hit = lambda key: f"{g[key]:7.3f}" if key in g else f"{'':>7s}"  # noqa: E731
        print(f"{g['model'][:24]:24s} {g['group']:14s} {g['n_tumor_slides']:5d} {f('tumor_share_median')} "
              f"{f('attn_tumor_mass_mean')} {f('enrichment_median')} {f('auc_attn_median')} {f('auc_cos_median')} "
              f"{hit(f'hit_attn@{k10}')} {hit(f'hit_cos@{k10}')} {f('slide_auc_margin_limit')} "
              f"{f(f'slide_auc_margin_top{k10}')} {f('spearman_margin_limit_vs_share')}")
    print(f"\nshare = median tumour share of the slide's patches; mass = mean attention mass on tumour (tumour query); "
          f"enrich = median mass / share; AUCatt / AUCcos = median within-slide patch AUC (query score / cos tumour); "
          f"hitA / hitC = share of slides with a tumour patch among the top-{k10} by attention / cos; sAUC_L / sAUC_T = "
          f"slide AUC vs every normal slide (LIMIT margin / CONCH top-{k10}); rho_L = Spearman(LIMIT margin, share)."
          f"\noutputs in {out}: per_slide.csv, summary.csv, top_patches.csv")


def write_csv(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
