#!/usr/bin/env python
"""Audit how well TCGA reports can be attributed to the slides they are paired with.

Why: TCGA pathology reports are CASE-level. A case contributes several blocks and slides, and the slide
barcode carries a vial/portion/slide index but NOT the surgical part letter used inside the report. PathAlign
(arXiv 2406.19578) used structured case-level metadata for TCGA rather than parsing report text for this
reason. Any sentence-to-patch or report-to-slide objective inherits whatever ambiguity is left.

What it measures, from the report feature file alone (plus the feature directory, to restrict to the slides
actually trained on):

  1. slides per case, and DIAGNOSTIC (DX) slides per case -- a case with two DX slides has one report for two
     slides, and the findings may belong to either
  2. report sharing -- how many slides are paired with a byte-identical report, i.e. how much the corpus is
     duplicated relative to its number of distinct reports
  3. part/specimen markers in the report text ("Part A", "A:", "SPECIMEN B", roman numerals) and how many
     distinct parts a report describes; a multi-part report cannot be attributed to one slide
  4. slide type and sample type -- frozen sections (TS/BS/MS) and non-tumour samples (type != 01) paired with
     a tumour report
  5. the headline figure: the fraction of training slides that are CLEANLY ATTRIBUTABLE, i.e. the only
     diagnostic slide of their case AND paired with a single-part report

Three part-marker patterns are reported separately rather than combined: TCGA reports are OCR'd and sentence
split, so line anchors are unreliable and no single pattern is definitive. Read the three as a range.

    python audit_report_attribution.py --txt-feats $TXT --features-dir $SLURM_TMPDIR/bags \
        --out-dir audit --write-clean-list audit/clean_slides.txt
"""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

# Part / specimen markers. OCR'd reports lose line structure, so each is reported on its own.
PART_PATTERNS = {
    "explicit_part":  re.compile(r"\b(?:PART|SPECIMEN|BLOCK)\s+([A-Z])\b", re.I),
    "letter_colon":   re.compile(r"(?:^|[\.\;\n]\s*)([A-Z])\s*[\.\):]\s+(?=[A-Z])"),
    "designated":     re.compile(r"\bdesignated\s+(?:as\s+)?[\"']?([A-Z])\b", re.I),
}
SLIDE_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2})([A-Z])-(\d{2})-([A-Z]{2})(\d+)")


def parse_slide_id(sid):
    """TCGA-3C-AALI-01Z-00-DX1[.uuid] -> dict(patient, sample_type, vial, portion, slide_type, slide_index)."""
    core = sid.split(".")[0]
    m = SLIDE_RE.match(core)
    if not m:
        return {"patient": core[:12], "sample_type": "", "vial": "", "portion": "",
                "slide_type": "", "slide_index": "", "parsed": False}
    p, st, vial, portion, sl, idx = m.groups()
    return {"patient": p, "sample_type": st, "vial": vial, "portion": portion,
            "slide_type": sl, "slide_index": int(idx), "parsed": True}


def report_text(texts, off, row):
    return " ".join(t.strip() for t in texts[int(off[row]):int(off[row + 1])])


def count_parts(text):
    out = {}
    for name, pat in PART_PATTERNS.items():
        letters = {m.group(1).upper() for m in pat.finditer(text)}
        out[name] = len(letters)
    return out


def pct(n, d):
    return f"{n:,} ({n / d:.1%})" if d else f"{n:,} (-)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--txt-feats", required=True, help="tcga_reports_<model>.pt")
    ap.add_argument("--features-dir", default=None,
                    help="restrict to slides that actually have features (.npy / .h5); omit to audit all")
    ap.add_argument("--out-dir", default="audit")
    ap.add_argument("--write-clean-list", default=None,
                    help="write the cleanly-attributable slide_ids to this file, one per line")
    ap.add_argument("--min-parts", type=int, default=2,
                    help="a report counts as multi-part at this many distinct markers (any pattern)")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    t = torch.load(a.txt_feats, map_location="cpu")
    for k in ("slide_ids", "sent_texts", "sent_offsets"):
        if k not in t:
            raise SystemExit(f"{a.txt_feats} has no '{k}'")
    slide_ids = list(t["slide_ids"])
    texts, off = t["sent_texts"], t["sent_offsets"]
    projects = list(t["projects"]) if t.get("projects") else [""] * len(slide_ids)

    have = None
    if a.features_dir:
        files = os.listdir(a.features_dir)
        have = {s[:-4] for s in files if s.endswith(".npy")} | {s[:-3] for s in files if s.endswith(".h5")}
        print(f"feature directory: {len(have):,} slides with features")

    rows, by_patient, by_report = [], defaultdict(list), defaultdict(list)
    for i, sid in enumerate(slide_ids):
        if have is not None and sid not in have:
            continue
        info = parse_slide_id(sid)
        txt = report_text(texts, off, i)
        parts = count_parts(txt)
        r = {"slide_id": sid, "project": projects[i], **info,
             "n_sentences": int(off[i + 1]) - int(off[i]), "report_chars": len(txt),
             "report_hash": hashlib.sha1(txt.encode()).hexdigest()[:12], **parts}
        rows.append(r)
        by_patient[info["patient"]].append(r)
        by_report[r["report_hash"]].append(r)

    n = len(rows)
    if n == 0:
        raise SystemExit("no slides to audit (check --features-dir)")

    # ---- per-case structure
    for r in rows:
        peers = by_patient[r["patient"]]
        r["n_slides_in_case"] = len(peers)
        r["n_dx_slides_in_case"] = sum(1 for p in peers if p["slide_type"] == "DX")
        r["n_slides_sharing_report"] = len(by_report[r["report_hash"]])
        r["max_parts"] = max(r[k] for k in PART_PATTERNS)
        r["is_multipart"] = int(r["max_parts"] >= a.min_parts)
        r["is_sole_dx"] = int(r["slide_type"] == "DX" and r["n_dx_slides_in_case"] == 1)
        r["cleanly_attributable"] = int(r["is_sole_dx"] and not r["is_multipart"])

    slides_per_case = Counter(len(v) for v in by_patient.values())
    dx_per_case = Counter(sum(1 for p in v if p["slide_type"] == "DX") for v in by_patient.values())
    share = Counter(len(v) for v in by_report.values())

    print(f"\n=== slides audited: {n:,}   cases: {len(by_patient):,}   distinct reports: {len(by_report):,}")
    print(f"    unparsed barcodes: {sum(1 for r in rows if not r['parsed']):,}")
    print("\n--- 1. slides per case")
    for k in sorted(slides_per_case):
        print(f"      {k} slide(s): {slides_per_case[k]:,} cases")
    print("    DIAGNOSTIC (DX) slides per case:")
    for k in sorted(dx_per_case):
        print(f"      {k} DX slide(s): {dx_per_case[k]:,} cases")
    multi_dx = sum(1 for r in rows if r["n_dx_slides_in_case"] > 1)
    print(f"    -> slides whose case has MORE THAN ONE diagnostic slide: {pct(multi_dx, n)}")

    print("\n--- 2. report sharing (slides paired with a byte-identical report)")
    for k in sorted(share):
        print(f"      report shared by {k} slide(s): {share[k]:,} reports")
    dup = sum(1 for r in rows if r["n_slides_sharing_report"] > 1)
    print(f"    -> slides whose report is shared with another slide: {pct(dup, n)}")
    print(f"    -> effective corpus size: {len(by_report):,} distinct reports for {n:,} slides "
          f"({n / max(1, len(by_report)):.2f} slides per report)")

    print(f"\n--- 3. part / specimen markers (>= {a.min_parts} distinct letters = multi-part)")
    for name in PART_PATTERNS:
        mp = sum(1 for r in rows if r[name] >= a.min_parts)
        any_ = sum(1 for r in rows if r[name] >= 1)
        print(f"      {name:<16s} any marker {pct(any_, n):>18s}   multi-part {pct(mp, n)}")
    mp_any = sum(r["is_multipart"] for r in rows)
    print(f"    -> multi-part by ANY pattern: {pct(mp_any, n)}")

    print("\n--- 4. slide and sample type")
    for key in ("slide_type", "sample_type"):
        c = Counter(r[key] for r in rows)
        print(f"      {key}: " + ", ".join(f"{k or '?'}={v:,}" for k, v in c.most_common(8)))
    nondx = sum(1 for r in rows if r["slide_type"] != "DX")
    nontumour = sum(1 for r in rows if r["sample_type"] not in ("01", ""))
    print(f"    -> non-diagnostic (frozen) slides: {pct(nondx, n)}")
    print(f"    -> sample type other than 01 (primary tumour): {pct(nontumour, n)}")

    clean = sum(r["cleanly_attributable"] for r in rows)
    print(f"\n=== 5. CLEANLY ATTRIBUTABLE (sole DX slide of its case AND single-part report): {pct(clean, n)}")
    print("    per project (slides, clean, share):")
    byproj = defaultdict(lambda: [0, 0])
    for r in rows:
        byproj[r["project"]][0] += 1
        byproj[r["project"]][1] += r["cleanly_attributable"]
    for p, (tot, cl) in sorted(byproj.items(), key=lambda kv: -kv[1][0])[:40]:
        print(f"      {p:<16s} {tot:>5,}  {cl:>5,}  {cl / tot:6.1%}")

    fields = ["slide_id", "project", "patient", "sample_type", "vial", "portion", "slide_type", "slide_index",
              "parsed", "n_sentences", "report_chars", "report_hash", *PART_PATTERNS, "max_parts",
              "n_slides_in_case", "n_dx_slides_in_case", "n_slides_sharing_report", "is_multipart",
              "is_sole_dx", "cleanly_attributable"]
    with open(out / "report_attribution_audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    summary = {"n_slides": n, "n_cases": len(by_patient), "n_distinct_reports": len(by_report),
               "slides_per_case": dict(slides_per_case), "dx_slides_per_case": dict(dx_per_case),
               "slides_sharing_report": dict(share),
               "frac_case_has_multiple_dx": multi_dx / n, "frac_report_shared": dup / n,
               "frac_multipart_any": mp_any / n, "frac_non_dx": nondx / n,
               "frac_non_primary_sample": nontumour / n, "frac_cleanly_attributable": clean / n,
               "per_project": {p: {"slides": t_, "clean": c_} for p, (t_, c_) in byproj.items()}}
    (out / "report_attribution_summary.json").write_text(json.dumps(summary, indent=2))
    if a.write_clean_list:
        Path(a.write_clean_list).write_text("\n".join(r["slide_id"] for r in rows if r["cleanly_attributable"]))
        print(f"\nwrote {clean:,} cleanly-attributable slide ids to {a.write_clean_list}")
    print(f"wrote {out/'report_attribution_audit.csv'} and {out/'report_attribution_summary.json'}")


if __name__ == "__main__":
    main()
