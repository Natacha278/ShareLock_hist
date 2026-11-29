#!/usr/bin/env python
"""
Compare the O1-B runs of a sweep folder (train_o1b_em.py / train_o1b_soft.py / train_o1b_pot.py outputs).

  python compare_o1b_runs.py --runs-dir $RUNS/reliability            # all three tables
  python compare_o1b_runs.py --runs-dir $RUNS/reliability --examples 5 --run combo

1. Validation per round (from each run's train_log.csv), with the change since round 0 (d_*): these are the
   numbers to choose settings on (validation splits only).
     val_auc_xproj  own slide vs same-organ OTHER-project slides (is the sentence more than its organ?)
     val_auc_same   own slide vs same-organ slides;  val_auc_other  vs other-organ slides
     val_null_rate  share of validation sentences without witnesses
     quilt_val_mean_recall, zs_mean (patch zero-shot, mean of 7), slide_zs_val_mean_top10
2. Final evaluation of the selected round (summary_o1b*.csv): patch zero-shot per dataset, zs_mean, slide
   zero-shot on the TEST slides. Benchmarks: report them, don't select on them.
3. E-step check (estep_round<r>.csv, last round by default): sentences grouped by keyword patterns
   (CATEGORIES below, edit freely), with per group the share kept (with witnesses), the mean number of
   witnesses, breadth (share of the slide passing the other-organ test) and, with --same-decoys, how often the
   same-organ test removed it. Wanted: diagnosis / histology kept, specimen / organ wording, lymph nodes,
   margins and measurements mostly dropped.
"""
import argparse
import glob
import re
from pathlib import Path

import pandas as pd

# keyword groups for the E-step check (first match wins; case-insensitive)
CATEGORIES = {
    "lymph nodes": r"lymph node|\bnodes?\b|\bpN\d",
    "margins": r"margin",
    "measurement": r"\d+(\.\d+)?\s*(x\s*\d+(\.\d+)?\s*)*(cm|mm)\b",
    "IHC / molecular": r"immunohisto|\bihc\b|stain|positive for|negative for|\bER\b|\bPR\b|her2|ki-?67|mutation",
    "grade / stage": r"\bgrade\b|nottingham|gleason|\bstage\b|\bpT\d|ajcc",
    "diagnosis / histology": r"carcinoma|adenoma|glioma|glioblastoma|melanoma|sarcoma|lymphoma|mesothelioma|"
                             r"seminoma|thymoma|tumou?r|neoplasm|malignan|invasive|in situ|necrosis|mitos",
    "specimen / organ": r"specimen|received|labeled|labelled|resection|excision|biopsy|lobe|segment|"
                        r"lobectomy|nephrectomy|mastectomy|tissue|organ|fragment|portion",
}
VAL_METRICS = ["val_auc_xproj", "val_auc_same", "val_auc_other", "val_null_rate", "quilt_val_mean_recall",
               "zs_mean", "slide_zs_val_mean_top10"]


def category(text):
    for name, pat in CATEGORIES.items():
        if re.search(pat, text, flags=re.I):
            return name
    return "other"


def run_dirs(root, only=None):
    out = []
    for d in sorted(Path(root).iterdir()):
        if (d / "train_log.csv").exists() and (only is None or d.name.startswith(only)):
            out.append(d)
    return out


def table_validation(dirs, metrics, last_only):
    rows = []
    for d in dirs:
        log = pd.read_csv(d / "train_log.csv")
        base = log[log["round"] == 0].iloc[0] if (log["round"] == 0).any() else None
        sel = log.tail(1) if last_only else log
        for _, r in sel.iterrows():
            row = {"run": d.name, "round": int(r["round"])}
            for m in metrics:
                if m in log.columns and pd.notna(r.get(m)):
                    row[m] = r[m]
                    if base is not None and pd.notna(base.get(m)) and r["round"] > 0:
                        row["d_" + m] = r[m] - base[m]
            rows.append(row)
    return pd.DataFrame(rows)


def table_final(root, only=None):
    frames = []
    for f in sorted(glob.glob(str(Path(root) / "summary_o1b*.csv"))):
        df = pd.read_csv(f)
        df.insert(1, "script", Path(f).stem.replace("summary_", ""))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if only:
        df = df[df["run"].str.startswith(only)]
    keep = ["run", "script", "selected_round", "select", "same_decoys", "specificity", "intra_negatives",
            "batch_organ", "quilt_weight"]
    keep += [c for c in df.columns if c.startswith("zs_")]
    keep += [c for c in ("slide_zs_test_lung_top10", "slide_zs_test_kidney_top10", "slide_zs_test_brain_top10",
                         "slide_zs_test_pancancer_top10", "slide_zs_test_mean_top10") if c in df.columns]
    return df[[c for c in keep if c in df.columns]]


def estep_table(d, rnd=None):
    files = sorted(d.glob("estep_round*.csv"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    if not files:
        return None, None
    f = files[-1] if rnd is None else d / f"estep_round{rnd}.csv"
    e = pd.read_csv(f)
    if "sent_weight" in e.columns:                                   # soft / pot: soft NULL below 0.5
        e["kept"] = e["sent_weight"] >= 0.5
        e["n_wit"] = e["sum_w"]
        k_other = e["hard_k_fdr"] if "hard_k_fdr" in e.columns else None
    else:
        e["kept"] = e["n_witnesses"] > 0
        e["n_wit"] = e["n_witnesses"]
        k_other = e["k_fdr"]
    e["category"] = e["text"].astype(str).map(category)
    if "k_same" in e.columns and k_other is not None:
        e["removed_by_same"] = (k_other > 0) & (e["k_same"] < k_other) & ~e["kept"]
    g = e.groupby("category")
    t = pd.DataFrame({"n": g.size(), "kept": g["kept"].mean(), "witnesses": g["n_wit"].mean()})
    if "breadth" in e.columns:
        t["breadth"] = g["breadth"].median()
    if "removed_by_same" in e.columns:
        t["removed_by_same_test"] = g["removed_by_same"].mean()
    return t.sort_values("n", ascending=False), (e, f.name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--run", default=None, help="only runs whose folder name starts with this")
    p.add_argument("--metrics", default=",".join(VAL_METRICS))
    p.add_argument("--last-round", action="store_true", help="validation table: only the last round of each run")
    p.add_argument("--round", type=int, default=None, help="E-step round to check (default: last)")
    p.add_argument("--examples", type=int, default=0, help="print N kept / dropped sentences per category")
    p.add_argument("--out", default=None, help="optional prefix for CSV copies of the tables")
    args = p.parse_args()

    dirs = run_dirs(args.runs_dir, args.run)
    if not dirs:
        raise SystemExit(f"no run with a train_log.csv in {args.runs_dir}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    fmt = {"float_format": "{:.4f}".format}

    print("=" * 30 + " 1. validation per round (choose settings on these)")
    v = table_validation(dirs, [m.strip() for m in args.metrics.split(",") if m.strip()], args.last_round)
    print(v.to_string(index=False, **fmt))

    print("\n" + "=" * 30 + " 2. final evaluation of the selected round (test benchmarks)")
    fin = table_final(args.runs_dir, args.run)
    print(fin.to_string(index=False, **fmt) if len(fin) else "(no summary_o1b*.csv yet)")

    print("\n" + "=" * 30 + " 3. E-step check by sentence group (kept = has witnesses)")
    tables = {}
    for d in dirs:
        t, info = estep_table(d, args.round)
        if t is None:
            continue
        tables[d.name] = t
        print(f"\n{d.name}  ({info[1]})")
        print(t.to_string(**fmt))
        if args.examples:
            e = info[0]
            for cat in t.index:
                sub = e[e["category"] == cat]
                for lab, part in (("kept", sub[sub["kept"]]), ("dropped", sub[~sub["kept"]])):
                    for txt in part["text"].head(args.examples):
                        print(f"    [{cat} | {lab}] {str(txt)[:140]}")
    if len(tables) > 1:
        print("\nshare kept by group, side by side:")
        print(pd.DataFrame({k: t["kept"] for k, t in tables.items()}).to_string(**fmt))

    if args.out:
        v.to_csv(f"{args.out}_validation.csv", index=False)
        if len(fin):
            fin.to_csv(f"{args.out}_final.csv", index=False)
        if tables:
            pd.concat(tables, names=["run"]).to_csv(f"{args.out}_estep.csv")
        print(f"\ntables saved with prefix {args.out}")


if __name__ == "__main__":
    main()
