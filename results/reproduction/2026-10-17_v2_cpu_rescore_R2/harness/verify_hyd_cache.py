"""R3 gate: build (or load) cache_xrig/mendeley_hyd.npz with the committed loader and check that
its y / group / stream / meta equal the mendeley_hyd arrays in the committed V2 score files.
No model is run. Exit status 0 only if every committed file matches exactly.

usage (from the scratch worktree root): python verify_hyd_cache.py <out.json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "experiments"))
import rigs  # noqa: E402  (committed code at 224ca5d)

out = Path(sys.argv[1])
cache = rigs.XRIG_CACHE / "mendeley_hyd.npz"
existed = cache.exists()
rw = rigs.load_rig("mendeley_hyd")
rep = {"cache": str(cache), "cache_existed_before": existed,
       "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
       "summary": rw.summary(), "n_dropped_dead": int(rw.n_dropped_dead), "committed": {}}
ok = True
for seed in (0, 1, 2):
    p = ROOT / "results" / "v2_cross_rig" / f"scores_xrig_sheffield_foldx_seed{seed}.npz"
    z = np.load(p, allow_pickle=False)
    r = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    for f in ("y", "group", "stream", "meta"):
        a, b = z[f"mendeley_hyd__{f}"], getattr(rw, f)
        r[f] = {"identical": bool(a.shape == b.shape and np.array_equal(a, b)),
                "committed_n": int(len(a)), "rebuilt_n": int(len(b))}
        ok &= r[f]["identical"]
    rep["committed"][p.name] = r
rep["gate"] = "PASS" if ok else "FAIL"
out.write_text(json.dumps(rep, indent=1))
print(rep["gate"], rep["summary"])
sys.exit(0 if ok else 1)
