"""Compare a reproduction eval JSON + scores npz with the committed V2 versions.

usage: compare_rescore.py <committed_eval.json> <new_eval.json> <committed_scores.npz> <new_scores.npz> [test_set ...]
Only the named test sets are compared (default: all in the new file).
"""
import json
import sys

import numpy as np


def leaves(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{p}.{k}" if p else k)
    elif isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
        for i, x in enumerate(d):
            yield f"{p}[{i}]", x
    else:
        yield p, d


def main():
    old_j, new_j, old_s, new_s = sys.argv[1:5]
    old, new = json.load(open(old_j)), json.load(open(new_j))
    sets = sys.argv[5:] or list(new["test_sets"])
    out = {"sets": sets}

    # top-level fitted things: thresholds, rms sign
    for k in ("thresholds", "rms_sign"):
        out[k] = {"committed": old.get(k), "rescore": new.get(k)}

    worst, n, n_exact, diffs = 0.0, 0, 0, []
    for ts in sets:
        a = dict(leaves(old["test_sets"][ts]))
        b = dict(leaves(new["test_sets"][ts]))
        missing = sorted(set(a) ^ set(b))
        if missing:
            out.setdefault("key_mismatch", {})[ts] = missing[:20]
        for k in sorted(set(a) & set(b)):
            x, y = a[k], b[k]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                n += 1
                d = abs(float(x) - float(y))
                n_exact += d == 0
                if d > worst:
                    worst = d
                if d > 1e-9:
                    diffs.append((d, f"{ts}.{k}", x, y))
            elif x != y:
                diffs.append((float("inf"), f"{ts}.{k}", x, y))
    diffs.sort(key=lambda t: -t[0])
    out["json"] = {"numeric_leaves": n, "exact": n_exact, "max_abs_diff": worst,
                   "largest_diffs": [list(t) for t in diffs[:12]]}

    zo, zn = np.load(old_s, allow_pickle=False), np.load(new_s, allow_pickle=False)
    sc = {}
    for ts in sets:
        for f in ("y", "group", "stream", "meta"):
            sc[f"{ts}__{f}_identical"] = bool(np.array_equal(zo[f"{ts}__{f}"], zn[f"{ts}__{f}"]))
        for m in ("model_f", "rms", "logreg"):
            k = f"{ts}__{m}"
            if k in zo and k in zn:
                a, b = zo[k].astype(np.float64), zn[k].astype(np.float64)
                sc[k] = {"n": int(len(a)), "max_abs_diff": float(np.max(np.abs(a - b))),
                         "exact_fraction": float(np.mean(a == b)),
                         "pearson_r": float(np.corrcoef(a, b)[0, 1])}
    out["scores"] = sc
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
