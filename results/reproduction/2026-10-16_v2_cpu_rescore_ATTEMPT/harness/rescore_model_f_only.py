"""Reproduction attempt (Model F only) for Mendeley-trained cross-rig V2 checkpoints.

The committed experiments/xrig_eval.py first fits the RMS / logistic-regression baselines on the
Mendeley accelerometer train groups. 20 of those 40 groups (Branched) are not on this machine,
so running the script end-to-end would silently fit the baselines on a subset. This harness
instead calls only the committed functions that do not need Mendeley data:
xrig_eval.pair_and_score (Model F logits on Sheffield) and xrig_eval.full_metrics, with the
threshold read from the committed training record. Nothing in the repository is written.

usage (from the rescore worktree root): python rescore_model_f_only.py <out_dir> <ckpt> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "experiments"))
import xrig_eval as E                  # noqa: E402  (committed code at 224ca5d)
import rigs                            # noqa: E402
from _common import get_device, load_model, _jsonable   # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
device = get_device()
rw = rigs.load_rig("sheffield")
for name in sys.argv[2:]:
    model, ck = load_model(name, device)
    stem = Path(name).stem
    assert ck["cfg"]["train_rig"] == "mendeley_acc" and ck["cfg"]["fold"] == -1, name
    thr = json.loads((E.OUT_DIR / f"{stem}.json").read_text())["threshold_val_youden"]
    s = E.pair_and_score(model, rw, 0, device)
    res = {"checkpoint": name, "note": "REPRODUCTION ATTEMPT, Model F only; baselines not refitted",
           "thresholds": {"model_f": thr},
           "test_sets": {"sheffield": {"summary": rw.summary(), "methods": {"model_f": {
               k: E.full_metrics(rw.y, s, rw.group, t, 2000, 0)
               for k, t in (("val_youden", thr), ("logit0", 0.0))}}}}}
    (out_dir / f"rescore_eval_{stem}.json").write_text(json.dumps(_jsonable(res), indent=1))
    np.savez_compressed(out_dir / f"rescore_scores_{stem}.npz", sheffield__model_f=s.astype(np.float32),
                        **{f"sheffield__{f}": getattr(rw, f) for f in ("y", "group", "stream", "meta")})
    print(stem, "window AUROC", res["test_sets"]["sheffield"]["methods"]["model_f"]["val_youden"]["auroc"])
