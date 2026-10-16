"""Compare one R2 re-score with the committed V2 eval under the fixed R2 comparison rules.

usage: compare_r2.py <committed_eval.json> <new_eval.json> <committed_scores.npz> <new_scores.npz>
                     <out.json> [--exact-ref-eval J --exact-ref-scores N] [--label L] [--sets S ...]

Rules (fixed 17 Oct 2026, before any R2 run):
  1. y / group / stream / meta identical                           (required)
  2. rms / logreg scores identical; any difference is recorded      (required)
  3. Model F logits: max abs error, max relative error, Pearson r and prediction changes
     at the committed thresholds are reported (descriptive)
  4. every AUROC, AUROC CI bound and group AUROC within 1e-3 of the committed value (required)
  5. with --exact-ref-*: every score and every numeric JSON leaf identical to that earlier
     re-score (max_abs_diff = 0; used for the R0 determinism control)
A failed rule is a DISCREPANCY to investigate; nothing is overwritten.
"""
import argparse
import json

import numpy as np

AUROC_TOL = 1e-3
ID_FIELDS = ("y", "group", "stream", "meta")


def leaves(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{p}.{k}" if p else k)
    elif isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
        for i, x in enumerate(d):
            yield f"{p}[{i}]", x
    else:
        yield p, d


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def auroc_leaf(k):
    return k.endswith(".auroc") or ".ci95.auroc[" in k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old_j"); ap.add_argument("new_j"); ap.add_argument("old_s"); ap.add_argument("new_s")
    ap.add_argument("out")
    ap.add_argument("--exact-ref-eval"); ap.add_argument("--exact-ref-scores")
    ap.add_argument("--label", default="")
    ap.add_argument("--sets", nargs="*")
    a = ap.parse_args()

    old, new = json.load(open(a.old_j)), json.load(open(a.new_j))
    zo, zn = np.load(a.old_s, allow_pickle=False), np.load(a.new_s, allow_pickle=False)
    sets = a.sets or list(new["test_sets"])
    rep = {"label": a.label, "sets": sets, "inputs": vars(a), "rules_failed": [],
           "thresholds": {"committed": old.get("thresholds"), "rescore": new.get("thresholds")}}
    fail = rep["rules_failed"]
    thr_old = old.get("thresholds") or {}

    # rules 1-3: scores
    sc = {}
    for ts in sets:
        for f in ID_FIELDS:
            same = bool(np.array_equal(zo[f"{ts}__{f}"], zn[f"{ts}__{f}"]))
            sc[f"{ts}__{f}_identical"] = same
            if not same:
                fail.append(f"rule1 {ts}.{f} differs")
        for m in ("model_f", "rms", "logreg"):
            k = f"{ts}__{m}"
            if k not in zn:
                continue
            x, y = zo[k].astype(np.float64), zn[k].astype(np.float64)
            d = np.abs(x - y)
            e = {"n": int(len(x)), "max_abs_err": float(d.max()), "exact_fraction": float(np.mean(d == 0)),
                 "pearson_r": float(np.corrcoef(x, y)[0, 1])}
            if m == "model_f":
                den = np.maximum(np.abs(x), 1e-6)
                e["max_rel_err"] = float((d / den).max())
                e["max_rel_err_where_abs_logit_ge_0.1"] = float((d / den)[np.abs(x) >= 0.1].max())
                e["n_abs_logit_lt_1e-3"] = int((np.abs(x) < 1e-3).sum())
                pc = {}
                for name, t in (("val_youden", thr_old.get("model_f")), ("logit0", 0.0)):
                    if t is None:
                        continue
                    po, pn = x >= t, y >= t
                    pc[name] = {"threshold": t, "n_changed": int((po != pn).sum()),
                                "neg_to_pos": int((~po & pn).sum()), "pos_to_neg": int((po & ~pn).sum())}
                e["prediction_changes"] = pc
            elif d.max() != 0:
                fail.append(f"rule2 {ts}.{m} scores differ (max {d.max():.3g})")
            sc[k] = e
    rep["scores"] = sc

    # rule 4 + full leaf diff
    diffs, n, n_exact, auroc_rows = [], 0, 0, []
    for ts in sets:
        A, B = dict(leaves(old["test_sets"][ts])), dict(leaves(new["test_sets"][ts]))
        only_new = sorted(set(B) - set(A))
        if only_new:
            rep.setdefault("keys_only_in_rescore", {})[ts] = only_new[:20]
        for k in sorted(set(A) & set(B)):
            x, y = A[k], B[k]
            if is_num(x) and is_num(y):
                n += 1
                dd = abs(float(x) - float(y))
                n_exact += dd == 0
                if dd > 0:
                    diffs.append([dd, f"{ts}.{k}", x, y])
                if auroc_leaf(k):
                    auroc_rows.append([f"{ts}.{k}", x, y, dd])
                    if dd > AUROC_TOL:
                        fail.append(f"rule4 {ts}.{k} |diff| {dd:.3g} > {AUROC_TOL}")
            elif x != y:
                diffs.append([float("inf"), f"{ts}.{k}", x, y])
                if auroc_leaf(k):
                    fail.append(f"rule4 {ts}.{k} not comparable ({x} vs {y})")
    diffs.sort(key=lambda t: -t[0])
    rep["json_vs_committed"] = {"numeric_leaves_compared": n, "exact": n_exact,
                                "largest_diffs": diffs[:15]}
    rep["auroc_comparison"] = {"tolerance": AUROC_TOL, "n": len(auroc_rows),
                               "max_abs_diff": max((r[3] for r in auroc_rows), default=None),
                               "rows": auroc_rows}

    # rule 5: exact match with an earlier re-score
    if a.exact_ref_eval:
        rj = json.load(open(a.exact_ref_eval))
        zr = np.load(a.exact_ref_scores, allow_pickle=False)
        worst, bad = 0.0, []
        for k in zr.files:
            if zr[k].dtype.kind in "fiu":
                dd = float(np.max(np.abs(zr[k].astype(np.float64) - zn[k].astype(np.float64)))) if len(zr[k]) else 0.0
            else:
                dd = 0.0 if np.array_equal(zr[k], zn[k]) else float("inf")
            worst = max(worst, dd)
            if dd:
                bad.append([k, dd])
        R, N = dict(leaves(rj["test_sets"])), dict(leaves(new["test_sets"]))
        for k in set(R) | set(N):
            x, y = R.get(k), N.get(k)
            dd = abs(float(x) - float(y)) if is_num(x) and is_num(y) else (0.0 if x == y else float("inf"))
            worst = max(worst, dd)
            if dd:
                bad.append([k, dd])
        tj = rj.get("thresholds"), new.get("thresholds")
        if tj[0] != tj[1]:
            bad.append(["thresholds", str(tj)])
            worst = max(worst, float("inf"))
        rep["exact_vs_reference_rescore"] = {"reference": a.exact_ref_eval, "max_abs_diff": worst,
                                             "differences": bad[:20]}
        if worst != 0:
            fail.append(f"rule5 not bit-identical to reference re-score (max_abs_diff {worst})")

    rep["verdict"] = "PASS" if not fail else "DISCREPANCY"
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(rep["verdict"], "|", "; ".join(fail) if fail else "all fixed rules met",
          "| AUROC max |diff|", rep["auroc_comparison"]["max_abs_diff"])


if __name__ == "__main__":
    main()
