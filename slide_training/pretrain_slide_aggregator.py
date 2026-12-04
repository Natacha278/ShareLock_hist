#!/usr/bin/env python
"""
Self-supervised pretraining of a SLIDE AGGREGATOR on frozen UNI2-h patch features (no text), then export of one
vector per slide in the --slide-feats format of train_slide_sharelock.py.

Stage 1 of "ShareLock at slide level": learn a slide space from the slides alone, freeze it, and only then fit the
small text map on reports (train_slide_sharelock.py --slide-embed file). Text never touches the aggregator.

VIEWS.  Two random spatial windows of the same slide (side drawn in [--win-min, --win-max] patches; 16 patches =
2 mm at 20x / 256 px), each subsampled to at most --view-patches patches. Windows with fewer than --min-view-patches
patches are enlarged (x2, up to 4 times, then the whole slide). --view-mode random = random patch subsets
(no coordinates needed).

AGGREGATORS (--arch)
  pool         gated attention pooling (Ilse et al.), hidden --attn-dim, on L2-normalised patches:
                   v = l2n( lambda * mean(x) + (1 - lambda) * sum_i a_i x_i ),   lambda = --mean-mix
               v is a convex combination of patch features, so it STAYS IN THE UNI2-h SPACE: the Phase-1 text map
               applies to it and train_slide_sharelock.py can use its residual head. The attention scorer is
               zero-initialised, so epoch 0 is exactly mean pooling. ~0.4M parameters.
  transformer  linear D -> --d-model, --layers pre-norm transformer layers with a CLS token and 2D sinusoidal
               positions (patch-grid units, relative to the view), output --d-model. A NEW space (train the text
               head from scratch: train_slide_sharelock.py picks --head fresh by itself).
  The loss goes through a projection head (MLP -> --proj-dim) that is discarded after training.

OBJECTIVE.  Symmetric InfoNCE between the two views of each slide (temperature --tau).
HOSPITAL SHORTCUT.  Two windows of one slide share stain and scanner, so "same slide" is easiest to detect by
hospital. --block-key site (default) builds each batch from --batch-blocks blocks of --block-size slides of ONE
tissue source site (TCGA barcode characters 6-7) and restricts the negatives to the slide's own block: stain then
cannot separate positives from negatives. Sites with too few training slides are pooled into mixed blocks
(reported). --block-key site_organ: same site and same organ; none: plain in-batch negatives.

DATA.  Every slide with a bag in --features-dir and coordinates in --coords-dir, WITH OR WITHOUT a report (text is
not used). Patients of the TCGA test split (split_of on the barcode, same rule as every other script) are
excluded from training; validation-split slides are only used by the probes.
  --features-dir  fp16 .npy bags (stage_bags.py, row order = TRIDENT order) or TRIDENT .h5
  --coords-dir    TRIDENT feature .h5 files (dataset 'coords') or patch files (<slide_id>_patches.h5), or .npy
                  [N, 2]; level-0 pixel coordinates, converted to grid units with attrs['patch_size_level0'] (or the
                  smallest coordinate step when absent). --coords-cache stores the grids (int16) for later runs.

MONITORING / SELECTION.  Every --eval-every epochs, slide vectors of a fixed set of probe slides (--probe-patches
cached patches each; train-split slides for fitting, validation-split slides for scoring) feed logistic-regression
probes: TCGA project (pancancer), lung / kidney / brain subtypes (balanced accuracy), and the HOSPITAL probe (site
of the slide). The same probes on mean pooling are computed once ('mean' row) as the bar to beat. Selection
(--select probe): mean balanced accuracy of the diagnostic probes, rejecting epochs whose hospital probe exceeds
mean pooling's by more than --site-guard (set a large value to disable). Probes use TCGA labels of TRAIN /
VALIDATION slides only; never the test split.

EXPORT.  With the selected checkpoint: whole-slide vectors (all patches, or --export-max-patches) of every slide of
--features-dir (test split included: nothing was trained on it) and of BRACS (--bracs-features-dir, + --bracs-coords-dir
for the transformer), written to --export as {slide_ids, features, meta{embed, space, img_dim}}. --export-only
--ckpt <model_best.pt> re-exports without training.

Outputs in <runs-dir>/<run-name>_MMDD-HHMM/: config.json, train_log.csv, model_best.pt, model_last.pt,
probes_epoch<e>.json, results.json; one row appended to <runs-dir>/summary_aggregator.csv.

Example (pool, site-blocked negatives), then ShareLock on the exported vectors:
  python pretrain_slide_aggregator.py --features-dir $SLURM_TMPDIR/bags --coords-dir $FEATS \
    --coords-cache $SCRATCH/slide_feats/tcga_grid_coords.pt --txt-feats $TXT \
    --bracs-features-dir $BRACS_WSI --export $SCRATCH/slide_feats/pool_ssl_v1.pt --run-name pool_ssl_v1
  python train_slide_sharelock.py ... --slide-feats $SCRATCH/slide_feats/pool_ssl_v1.pt --slide-embed file \
    --patch-logits-from $SCRATCH/slide_feats/mean_uni2h_small.pt
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse
import csv
import json
import math
import platform
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import pathlib, sys  # noqa: E401  (shared modules live in ../utils)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "utils"))

from tcga_bags import split_of
from train_limit import lr_at, organ_of, set_seed
from train_projection import append_summary
from train_slide_text import unique_dir

SUBTYPE_TASKS = {"lung": ["LUAD", "LUSC"], "kidney": ["KIRC", "KIRP", "KICH"], "brain": ["GBM", "LGG"]}


def l2n(x):
    return F.normalize(x.float(), dim=-1)


def project_label(p):
    p = str(p).replace("TCGA-", "").upper()
    return "COLORECTAL" if p in ("COAD", "READ") else p


# ============================================================================ files
def list_bags(features_dir):
    """slide_id -> path; fp16 .npy (stage_bags.py) preferred over TRIDENT .h5."""
    out = {}
    for f in os.listdir(features_dir):
        if f.endswith(".npy") and not f.endswith(".part.npy"):
            out[f[:-4]] = os.path.join(features_dir, f)
    for f in os.listdir(features_dir):
        if f.endswith(".h5"):
            out.setdefault(f[:-3], os.path.join(features_dir, f))
    return out


def bag_len(path):
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r").shape[-2]
    import h5py
    with h5py.File(path, "r") as f:
        return f["features"].shape[-2]


def read_rows(path, rows=None):
    """Patch features (float32) of a bag; rows: sorted indices (None = all)."""
    if path.endswith(".npy"):
        x = np.load(path, mmap_mode="r")
        x = x[0] if x.ndim == 3 else x
        return np.asarray(x if rows is None else x[rows], dtype=np.float32)
    import h5py
    with h5py.File(path, "r") as f:
        d = f["features"]
        if d.ndim == 3:
            return np.asarray(d[0] if rows is None else d[0][rows], dtype=np.float32)
        return np.asarray(d[:] if rows is None else d[rows], dtype=np.float32)


def find_coords_file(coords_dir, sid):
    for name in (f"{sid}.h5", f"{sid}_patches.h5", f"{sid}.npy"):
        p = os.path.join(coords_dir, name)
        if os.path.exists(p):
            return p
    return None


def read_grid(path):
    """Level-0 pixel coordinates -> integer patch-grid coordinates [N, 2] (int16)."""
    step = None
    if path.endswith(".npy"):
        c = np.load(path)
    else:
        import h5py
        with h5py.File(path, "r") as f:
            d = f["coords"]
            c = d[:]
            for k in ("patch_size_level0", "patch_size_lv0"):
                if k in d.attrs:
                    step = float(d.attrs[k])
                    break
    c = np.asarray(c).reshape(-1, 2).astype(np.int64)
    if step is None:
        diffs = [np.diff(np.unique(c[:, a])) for a in (0, 1)]
        diffs = np.concatenate([d[d > 0] for d in diffs]) if any(len(d) for d in diffs) else np.array([1])
        step = float(diffs.min()) if len(diffs) else 1.0
    g = np.round((c - c.min(0)) / step).astype(np.int64)
    if g.max() > np.iinfo(np.int16).max:
        raise ValueError(f"{path}: grid too large for int16")
    return g.astype(np.int16)


def load_grids(ids, coords_dir, cache, workers=16):
    """{slide_id: grid [N, 2] int16}, read in parallel; --coords-cache reused / extended."""
    grids = {}
    if cache and os.path.exists(cache):
        grids = {k: v.numpy() for k, v in torch.load(cache).items()}
        print(f"coordinates: {len(grids):,} slides from {cache}", flush=True)
    todo = [s for s in ids if s not in grids]
    if todo:
        if not coords_dir:
            raise SystemExit(f"{len(todo)} slides have no cached coordinates and no --coords-dir")
        t0 = time.time()

        def one(s):
            p = find_coords_file(coords_dir, s)
            return s, (read_grid(p) if p else None)

        with ThreadPoolExecutor(workers) as ex:
            for k, (s, g) in enumerate(ex.map(one, todo), 1):
                if g is not None:
                    grids[s] = g
                if k % 2000 == 0:
                    print(f"  coordinates: {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        print(f"coordinates read for {sum(s in grids for s in todo):,} of {len(todo):,} slides in "
              f"{time.time() - t0:.0f}s", flush=True)
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: torch.from_numpy(v) for k, v in grids.items()}, cache)
            print(f"  cached to {cache}", flush=True)
    return grids


# ============================================================================ views
def sample_view(grid, n, rng, args):
    """Row indices (sorted) of one view of a slide with patch-grid coordinates `grid` [n, 2] (or None)."""
    if args.view_mode == "random" or grid is None:
        k = min(n, args.view_patches)
        return np.sort(rng.choice(n, k, replace=False))
    c = grid[rng.integers(n)].astype(np.int64)
    w = rng.uniform(args.win_min, args.win_max)
    rows = None
    for _ in range(5):
        m = (np.abs(grid[:, 0] - c[0]) <= w / 2) & (np.abs(grid[:, 1] - c[1]) <= w / 2)
        if m.sum() >= args.min_view_patches:
            rows = np.flatnonzero(m)
            break
        w *= 2
    if rows is None:
        rows = np.arange(n)
    if len(rows) > args.view_patches:
        rows = np.sort(rng.choice(rows, args.view_patches, replace=False))
    return rows


class TwoViews(Dataset):
    def __init__(self, paths, lens, grids, args, seed):
        self.paths, self.lens, self.grids, self.args, self.seed = paths, lens, grids, args, seed
        self.epoch = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        out = []
        for _ in range(2):
            rows = sample_view(self.grids[i], self.lens[i], rng, self.args)
            x = torch.from_numpy(read_rows(self.paths[i], rows)).half()
            g = torch.from_numpy(self.grids[i][rows].astype(np.int64)) if self.grids[i] is not None \
                else torch.zeros(len(rows), 2, dtype=torch.long)
            out.append((x, g - g.min(0).values if len(g) else g))
        return out, i


def pad(items):
    """[(x [n, D], g [n, 2])] -> X [B, N, D], G [B, N, 2], mask [B, N]."""
    n = max(len(x) for x, _ in items)
    B, D = len(items), items[0][0].shape[1]
    X = torch.zeros(B, n, D, dtype=items[0][0].dtype)
    G = torch.zeros(B, n, 2, dtype=torch.long)
    M = torch.zeros(B, n, dtype=torch.bool)
    for b, (x, g) in enumerate(items):
        X[b, :len(x)], G[b, :len(x)], M[b, :len(x)] = x, g, True
    return X, G, M


def collate_views(batch):
    v1 = pad([b[0][0] for b in batch])
    v2 = pad([b[0][1] for b in batch])
    return v1, v2, torch.tensor([b[1] for b in batch])


class BlockBatches(torch.utils.data.Sampler):
    """Batches of `n_blocks` blocks of `block` slide indices sharing a key (site / site+organ); keys with fewer than
    `block` slides are pooled into mixed blocks. Yields flat index lists; block id = position // block."""

    def __init__(self, keys, block, n_blocks, seed):
        self.block, self.n_blocks, self.seed, self.epoch = block, n_blocks, seed, 0
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        self.big = [g for g in groups.values() if len(g) >= block]
        self.small = [i for g in groups.values() if len(g) < block for i in g]
        self.n_keys_big, self.n_mixed = len(self.big), len(self.small)

    def _blocks(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        blocks = []
        for g in self.big:
            g = rng.permutation(g)
            blocks += [list(g[s:s + self.block]) for s in range(0, len(g) - self.block + 1, self.block)]
        s_ = rng.permutation(self.small)
        blocks += [list(s_[s:s + self.block]) for s in range(0, len(s_) - self.block + 1, self.block)]
        return [blocks[k] for k in rng.permutation(len(blocks))]

    def __iter__(self):
        blocks = self._blocks()
        self.epoch += 1
        for s in range(0, len(blocks) - self.n_blocks + 1, self.n_blocks):
            yield [i for b in blocks[s:s + self.n_blocks] for i in b]

    def __len__(self):
        n = sum(len(g) // self.block for g in self.big) + len(self.small) // self.block
        return n // self.n_blocks


# ============================================================================ models
class GatedAttentionPool(nn.Module):
    """v = l2n(lam * mean + (1 - lam) * attention pool) of L2-normalised patches: stays in the patch space."""

    def __init__(self, dim, attn_dim=128, mean_mix=0.5, dropout=0.0):
        super().__init__()
        self.V, self.U = nn.Linear(dim, attn_dim), nn.Linear(dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)                              # uniform attention at init: epoch 0 = mean pooling
        self.drop, self.mean_mix, self.out_dim = nn.Dropout(dropout), mean_mix, dim

    def forward(self, x, g, mask, return_attn=False):
        x = l2n(x)
        s = self.w(self.drop(torch.tanh(self.V(x)) * torch.sigmoid(self.U(x)))).squeeze(-1)
        a = s.float().masked_fill(~mask, float("-inf")).softmax(-1)
        m = mask.float()
        mean = (x * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        att = torch.einsum("bn,bnd->bd", a, x)
        v = l2n(self.mean_mix * mean + (1 - self.mean_mix) * att)
        return (v, a) if return_attn else v


def sincos_2d(g, d):
    """g [B, N, 2] integer grid -> [B, N, d] sinusoidal embedding (d/2 per axis)."""
    half = d // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, half, 2, device=g.device).float() / half)
    out = []
    for a in (0, 1):
        ang = g[..., a:a + 1].float() * freq
        out += [ang.sin(), ang.cos()]
    return torch.cat(out, -1)


class SlideTransformer(nn.Module):
    def __init__(self, dim, d_model=512, layers=2, heads=8, dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.d_model, self.out_dim = d_model, d_model

    def forward(self, x, g, mask, return_attn=False):
        h = self.inp(l2n(x)) + sincos_2d(g, self.d_model).to(x.device)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
        keep = torch.cat([torch.ones(len(h), 1, dtype=torch.bool, device=mask.device), mask], 1)
        h = self.enc(h, src_key_padding_mask=~keep)
        v = l2n(self.norm(h[:, 0]))
        return (v, None) if return_attn else v


class SSLModel(nn.Module):
    def __init__(self, aggregator, proj_dim=256, hidden=2048):
        super().__init__()
        self.agg = aggregator
        d = aggregator.out_dim
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, proj_dim))

    def forward(self, x, g, mask):
        return l2n(self.proj(self.agg(x, g, mask)))


def block_infonce(z1, z2, tau, block):
    """Symmetric InfoNCE between views; negatives restricted to the slide's own block (block <= 0: whole batch)."""
    logits = z1 @ z2.t() / tau
    if block > 0:
        bid = torch.arange(len(z1), device=z1.device) // block
        logits = logits.masked_fill(bid[:, None] != bid[None], float("-inf"))
    t = torch.arange(len(z1), device=z1.device)
    loss = 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.t(), t))
    acc = float((logits.argmax(1) == t).float().mean())
    return loss, acc


# ============================================================================ probes
def fit_probe(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr), ytr)
    return float(balanced_accuracy_score(yva, clf.predict(sc.transform(Xva))))


def run_probes(Etr, Eva, lab_tr, lab_va, site_tr, site_va, min_per_class=10):
    """Diagnostic probes (project + subtypes) and the hospital probe; returns {name: balanced accuracy}."""
    Etr, Eva = np.asarray(Etr), np.asarray(Eva)
    out = {}

    def task(name, ytr, yva, classes=None):
        ytr, yva = np.asarray(ytr), np.asarray(yva)
        if classes is None:
            vals, cnt = np.unique(ytr, return_counts=True)
            classes = [v for v, c in zip(vals, cnt) if c >= min_per_class and v != ""]
        classes = [c for c in classes if (ytr == c).sum() >= 2 and (yva == c).any()]
        if len(classes) < 2:
            return
        mtr, mva = np.isin(ytr, classes), np.isin(yva, classes)
        out[name] = fit_probe(Etr[mtr], ytr[mtr], Eva[mva], yva[mva])

    task("probe_pancancer", lab_tr, lab_va)
    for t, cls in SUBTYPE_TASKS.items():
        task(f"probe_{t}", lab_tr, lab_va, cls)
    diag = [v for k, v in out.items()]
    if diag:
        out["probe_mean"] = float(np.mean(diag))
    task("probe_site", site_tr, site_va)
    return out


# ============================================================================ main
def build_model(args, dim):
    if args.arch == "pool":
        agg = GatedAttentionPool(dim, args.attn_dim, args.mean_mix, args.dropout)
    else:
        agg = SlideTransformer(dim, args.d_model, args.layers, args.heads, args.dropout)
    return SSLModel(agg, args.proj_dim)


@torch.no_grad()
def embed_whole(agg, paths, grids, device, max_patches=0, seed=0, chunk_rows=None, log_every=1000, tag=""):
    """One vector per slide from all its patches (or a fixed random subset)."""
    agg.eval()
    out, t0 = [], time.time()
    for k, (p, g) in enumerate(zip(paths, grids)):
        n = bag_len(p)
        rows = None
        if max_patches and n > max_patches:
            rows = np.sort(np.random.default_rng([seed, k]).choice(n, max_patches, replace=False))
        x = torch.from_numpy(read_rows(p, rows)).to(device)
        gg = torch.from_numpy((g if rows is None else g[rows]).astype(np.int64)).to(device) if g is not None \
            else torch.zeros(len(x), 2, dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            v = agg(x[None], gg[None] - gg.min(0).values, torch.ones(1, len(x), dtype=torch.bool, device=device))
        out.append(v[0].float().cpu())
        if log_every and (k + 1) % log_every == 0:
            print(f"  {tag}embedding: {k + 1}/{len(paths)} slides ({time.time() - t0:.0f}s)", flush=True)
    return torch.stack(out) if out else torch.empty(0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--features-dir", required=True, help="fp16 .npy bags (stage_bags.py) or TRIDENT .h5")
    g.add_argument("--coords-dir", default=None, help="TRIDENT .h5 with 'coords' (features or *_patches.h5) or .npy")
    g.add_argument("--coords-cache", default=None, help="torch file of int16 patch grids, written / reused")
    g.add_argument("--txt-feats", default=None, help="tcga_reports_<model>.pt: projects of the paired slides "
                                                     "(for the probes and site+organ blocks); text is not used")
    g.add_argument("--val-frac", type=float, default=0.1)
    g.add_argument("--test-frac", type=float, default=0.1)
    g.add_argument("--paired-only", action="store_true", help="train only on slides that have a report")
    g = p.add_argument_group("views")
    g.add_argument("--view-mode", choices=["window", "random"], default="window")
    g.add_argument("--win-min", type=float, default=16, help="window side, patches (16 = 2 mm at 20x/256px)")
    g.add_argument("--win-max", type=float, default=48)
    g.add_argument("--min-view-patches", type=int, default=64)
    g.add_argument("--view-patches", type=int, default=1024)
    g = p.add_argument_group("model")
    g.add_argument("--arch", choices=["pool", "transformer"], default="pool")
    g.add_argument("--attn-dim", type=int, default=128)
    g.add_argument("--mean-mix", type=float, default=0.5, help="pool: weight of the plain mean in the output")
    g.add_argument("--d-model", type=int, default=512)
    g.add_argument("--layers", type=int, default=2)
    g.add_argument("--heads", type=int, default=8)
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--proj-dim", type=int, default=256)
    g = p.add_argument_group("objective / optimisation")
    g.add_argument("--block-key", choices=["site", "site_organ", "none"], default="site")
    g.add_argument("--block-size", type=int, default=16, help="slides per block (negatives stay within a block)")
    g.add_argument("--batch-blocks", type=int, default=8, help="blocks per batch (batch = blocks x block size)")
    g.add_argument("--tau", type=float, default=0.1)
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--lr", type=float, default=2e-4)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--warmup-steps", type=int, default=100)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g = p.add_argument_group("probes / selection")
    g.add_argument("--eval-every", type=int, default=5)
    g.add_argument("--probe-patches", type=int, default=1024, help="cached patches per probe slide")
    g.add_argument("--probe-train-slides", type=int, default=2000)
    g.add_argument("--select", choices=["probe", "last"], default="probe")
    g.add_argument("--site-guard", type=float, default=0.05,
                   help="reject epochs whose hospital probe exceeds mean pooling's by more than this")
    g = p.add_argument_group("export")
    g.add_argument("--export", default=None, help="slide vectors (train_slide_sharelock.py --slide-feats format)")
    g.add_argument("--export-max-patches", type=int, default=0, help="0 = all patches")
    g.add_argument("--export-only", action="store_true")
    g.add_argument("--ckpt", default=None, help="model_best.pt to export from (--export-only)")
    g.add_argument("--bracs-features-dir", default=None)
    g.add_argument("--bracs-coords-dir", default=None, help="needed by --arch transformer only")
    g = p.add_argument_group("misc")
    g.add_argument("--num-workers", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--allow-cpu", action="store_true")
    g.add_argument("--runs-dir", default="runs_aggregator")
    g.add_argument("--run-name", default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("no GPU visible to PyTorch; --allow-cpu to force")
    print(f"device: {device} ({torch.cuda.get_device_name() if device == 'cuda' else 'CPU'})", flush=True)

    # ------------------------------------------------------------ slides
    bags = list_bags(args.features_dir)
    projects = {}
    if args.txt_feats:
        t = torch.load(args.txt_feats, map_location="cpu")
        projects = dict(zip(t["slide_ids"], t.get("projects") or [""] * len(t["slide_ids"])))
        del t
    ids = sorted(s for s in bags if not args.paired_only or s in projects)
    need_coords = args.view_mode == "window" or args.arch == "transformer"
    grids = load_grids(ids, args.coords_dir, args.coords_cache, args.num_workers) if need_coords else {}
    lens, keep = {}, []
    t0 = time.time()
    with ThreadPoolExecutor(args.num_workers) as ex:
        for s, n in zip(ids, ex.map(lambda s: bag_len(bags[s]), ids)):
            lens[s] = n
    bad = 0
    for s in ids:
        if lens[s] == 0:
            continue
        if need_coords:
            if s not in grids or len(grids[s]) != lens[s]:
                bad += 1
                continue
        keep.append(s)
    if bad:
        print(f"WARNING: {bad} slides skipped (no coordinates, or coordinate count != feature count)", flush=True)
    ids = keep
    barcode = {s: s[:12] for s in ids}
    split = {s: split_of(barcode[s], args.val_frac, args.test_frac) for s in ids}
    site = {s: s[5:7] if s.startswith("TCGA-") else "unk" for s in ids}
    label = {s: project_label(projects[s]) if s in projects else "" for s in ids}
    organ = {s: organ_of(projects[s]) if s in projects else "unk" for s in ids}
    train_ids = [s for s in ids if split[s] == "train"]
    val_ids = [s for s in ids if split[s] == "val"]
    print(f"slides with bags{' + coordinates' if need_coords else ''}: {len(ids):,} ({time.time() - t0:.0f}s)  |  "
          f"SSL training {len(train_ids):,} ({sum(s in projects for s in train_ids):,} with a report)  val "
          f"{len(val_ids):,}  test {sum(split[s] == 'test' for s in ids):,} (not trained on)  |  sites "
          f"{len(set(site[s] for s in train_ids))}", flush=True)
    dim = read_rows(bags[ids[0]], np.arange(1)).shape[1]

    model = build_model(args, dim).to(device)
    run_dir = None
    if args.export_only:
        if not (args.ckpt and args.export):
            raise SystemExit("--export-only needs --ckpt and --export")
        ck = torch.load(args.ckpt, map_location="cpu")
        for k, v in ck.get("args", {}).items():
            if k in ("arch", "attn_dim", "mean_mix", "d_model", "layers", "heads", "proj_dim"):
                setattr(args, k, v)
        model = build_model(args, dim).to(device)
        model.load_state_dict(ck["state_dict"])
        run_name = ck.get("run", Path(args.ckpt).parent.name)
    else:
        run_dir = unique_dir(Path(args.runs_dir) / f"{args.run_name or 'agg_' + args.arch}_{datetime.now():%m%d-%H%M}")
        run_name = run_dir.name
        print(f"run dir: {run_dir}", flush=True)

    # ------------------------------------------------------------ train
    best_epoch = None
    if not args.export_only:
        keys = {"site": [site[s] for s in train_ids], "site_organ": [f"{site[s]}|{organ[s]}" for s in train_ids],
                "none": ["all"] * len(train_ids)}[args.block_key]
        sampler = BlockBatches(keys, args.block_size, args.batch_blocks, args.seed)
        block = args.block_size if args.block_key != "none" else 0
        print(f"batches: {args.batch_blocks} blocks x {args.block_size} slides ({args.block_key}); "
              f"{sampler.n_keys_big} keys with full blocks, {sampler.n_mixed:,} slides from smaller keys in mixed "
              f"blocks; {len(sampler)} steps / epoch", flush=True)
        ds = TwoViews([bags[s] for s in train_ids], [lens[s] for s in train_ids],
                      [grids.get(s) for s in train_ids], args, args.seed)
        dl = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_views, num_workers=args.num_workers,
                        pin_memory=device == "cuda", persistent_workers=False)

        # probe slides: fixed patch subsets cached once
        prng = np.random.default_rng(args.seed + 5)
        ptr = [s for s in train_ids if label[s]]
        ptr = list(prng.choice(ptr, min(args.probe_train_slides, len(ptr)), replace=False)) if ptr else []
        pva = [s for s in val_ids if label[s]]
        probe_cache = {}
        if ptr and pva:
            t0 = time.time()

            def load_probe(s):
                n = lens[s]
                rows = np.sort(np.random.default_rng([args.seed, zlib.crc32(s.encode())]).choice(
                    n, min(n, args.probe_patches), replace=False))
                gg = grids[s][rows].astype(np.int64) if s in grids else np.zeros((len(rows), 2), np.int64)
                return s, torch.from_numpy(read_rows(bags[s], rows)).half(), torch.from_numpy(gg - gg.min(0))

            with ThreadPoolExecutor(args.num_workers) as ex:
                for s, x, gg in ex.map(load_probe, ptr + pva):
                    probe_cache[s] = (x, gg)
            gb = sum(x.numel() * 2 for x, _ in probe_cache.values()) / 1e9
            print(f"probe cache: {len(ptr)} train + {len(pva)} val slides x {args.probe_patches} patches "
                  f"({gb:.1f} GB, {time.time() - t0:.0f}s)", flush=True)
        else:
            print("no TCGA projects (--txt-feats) for train/val slides: probes disabled, --select last")
            args.select = "last"

        @torch.no_grad()
        def probe_vectors(agg, sids):
            agg.eval()
            out = []
            for s in sids:
                x, gg = probe_cache[s]
                x, gg = x.to(device)[None], gg.to(device)[None]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    out.append(agg(x, gg, torch.ones(x.shape[:2], dtype=torch.bool, device=device))[0].float().cpu())
            return torch.stack(out).numpy()

        def probes(agg):
            if not probe_cache:
                return {}
            Etr, Eva = probe_vectors(agg, ptr), probe_vectors(agg, pva)
            return run_probes(Etr, Eva, [label[s] for s in ptr], [label[s] for s in pva],
                              [site[s] for s in ptr], [site[s] for s in pva])

        mean_probe = {}
        if probe_cache:
            mean_pool = GatedAttentionPool(dim, mean_mix=1.0).to(device)          # exact mean pooling
            mean_probe = probes(mean_pool)
            print("mean pooling (the bar to beat): " + "  ".join(f"{k} {v:.4f}" for k, v in mean_probe.items()),
                  flush=True)

        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr,
                                weight_decay=args.weight_decay)
        total = max(1, len(sampler) * args.epochs)
        n_params = sum(q.numel() for q in model.agg.parameters())
        config = {"args": vars(args), "n_params_aggregator": n_params, "dim": dim,
                  "data": {"n_slides": len(ids), "n_train": len(train_ids), "n_val": len(val_ids),
                           "n_probe_train": len(ptr), "n_probe_val": len(pva)},
                  "mean_pool_probes": mean_probe,
                  "env": {"torch": torch.__version__, "python": platform.python_version(),
                          "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                          "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "start": datetime.now().isoformat()}}
        (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        print(f"aggregator {args.arch}: {n_params:,} params; lr {args.lr}  tau {args.tau}  epochs {args.epochs}",
              flush=True)

        def save(path, ep, metrics):
            torch.save({"state_dict": model.state_dict(), "args": vars(args), "epoch": ep, "metrics": metrics,
                        "dim": dim, "run": run_name, "source": "pretrain_slide_aggregator.py"}, path)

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

        def score(row):
            if args.select == "last":
                return 0.0
            if "probe_site" in row and "probe_site" in mean_probe and \
                    row["probe_site"] > mean_probe["probe_site"] + args.site_guard:
                return -1e9
            return row.get("probe_mean", -1.0)

        row = {"epoch": 0, **probes(model.agg)}
        write_log(row)
        print("epoch   0  " + "  ".join(f"{k} {v:.4f}" for k, v in row.items() if k != "epoch"), flush=True)
        best, best_epoch = score(row), 0
        save(run_dir / "model_best.pt", 0, row)
        step, t_start = 0, time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            ds.epoch = epoch
            losses, accs, t_ep, t_data, t_last = [], [], time.time(), 0.0, time.time()
            for (X1, G1, M1), (X2, G2, M2), _ in dl:
                t_data += time.time() - t_last
                for gr in opt.param_groups:
                    gr["lr"] = lr_at(step, total, args.warmup_steps, args.lr)
                X1, G1, M1 = X1.to(device, non_blocking=True), G1.to(device), M1.to(device)
                X2, G2, M2 = X2.to(device, non_blocking=True), G2.to(device), M2.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    z1, z2 = model(X1, G1, M1), model(X2, G2, M2)
                loss, acc = block_infonce(z1.float(), z2.float(), args.tau, block)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                losses.append(loss.item())
                accs.append(acc)
                step += 1
                t_last = time.time()
            row = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else float("nan"),
                   "view_top1": float(np.mean(accs)) if accs else float("nan"), "lr": opt.param_groups[0]["lr"],
                   "epoch_s": round(time.time() - t_ep), "data_wait_s": round(t_data)}
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                pr = probes(model.agg)
                row.update(pr)
                (run_dir / f"probes_epoch{epoch}.json").write_text(json.dumps(pr, indent=2))
                if args.select == "last" or score(row) > best:
                    best, best_epoch = score(row), epoch
                    save(run_dir / "model_best.pt", epoch, row)
            write_log(row)
            print(f"epoch {epoch:3d}  loss {row['loss']:.4f}  view top1 {row['view_top1']:.3f}  "
                  f"{row['epoch_s']}s ({row['data_wait_s']}s data)  "
                  + "  ".join(f"{k} {row[k]:.4f}" for k in row if k.startswith("probe_")), flush=True)
        save(run_dir / "model_last.pt", args.epochs, row)
        ck = torch.load(run_dir / "model_best.pt", map_location=device)
        model.load_state_dict(ck["state_dict"])
        print(f"\nselected epoch {best_epoch} ({args.select}); mean pooling: "
              + "  ".join(f"{k} {v:.4f}" for k, v in mean_probe.items()), flush=True)
        (run_dir / "results.json").write_text(json.dumps({"selected_epoch": best_epoch, "selected": ck["metrics"],
                                                          "mean_pool": mean_probe,
                                                          "train_time_s": round(time.time() - t_start)}, indent=2))
        summary = {"run": run_name, "arch": args.arch, "block_key": args.block_key, "view_mode": args.view_mode,
                   "epochs": args.epochs, "lr": args.lr, "tau": args.tau, "seed": args.seed,
                   "selected_epoch": best_epoch,
                   **{k: round(v, 4) for k, v in ck["metrics"].items() if k.startswith("probe_")},
                   **{f"mean_{k}": round(v, 4) for k, v in mean_probe.items()}}
        append_summary(Path(args.runs_dir) / "summary_aggregator.csv", summary, list(summary))

    # ------------------------------------------------------------ export
    if args.export:
        t0 = time.time()
        print(f"\nexport: whole-slide vectors of {len(ids):,} TCGA slides"
              + (f" ({args.export_max_patches} patches max)" if args.export_max_patches else " (all patches)"), flush=True)
        E = embed_whole(model.agg, [bags[s] for s in ids], [grids.get(s) for s in ids], device,
                        args.export_max_patches, args.seed, tag="TCGA ")
        out_ids, feats = list(ids), [E]
        if args.bracs_features_dir:
            bb = list_bags(args.bracs_features_dir)
            bids = sorted(bb)
            bgrids = [None] * len(bids)
            if args.arch == "transformer":
                if not args.bracs_coords_dir:
                    print("WARNING: --arch transformer needs --bracs-coords-dir: BRACS not exported")
                    bids = []
                else:
                    gmap = load_grids(bids, args.bracs_coords_dir, None, args.num_workers)
                    bids = [s for s in bids if s in gmap and len(gmap[s]) == bag_len(bb[s])]
                    bgrids = [gmap[s] for s in bids]
            if bids:
                Eb = embed_whole(model.agg, [bb[s] for s in bids], bgrids, device, args.export_max_patches,
                                 args.seed, tag="BRACS ")
                out_ids += bids
                feats.append(Eb)
                print(f"  BRACS: {len(bids)} slides", flush=True)
        F_ = torch.cat(feats)
        meta = {"version": 1, "embed": f"{args.arch}_ssl:{run_name}", "space": "patch" if args.arch == "pool" else "new",
                "img_dim": int(F_.shape[1]), "selected_epoch": best_epoch, "ckpt": str(args.ckpt or run_dir),
                "export_max_patches": args.export_max_patches, "created": datetime.now().isoformat()}
        Path(args.export).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"slide_ids": out_ids, "features": F_.half(), "meta": meta}, args.export)
        print(f"exported {len(out_ids):,} slide vectors (dim {F_.shape[1]}, space '{meta['space']}') to {args.export} "
              f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
