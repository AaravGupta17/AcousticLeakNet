# V2 checkpoint re-score: reproduction attempt (partial)

- **Date:** 16 Oct 2026. **Status:** partial reproduction attempt. These files are **not** V2
  results and do not replace anything in `results/v2_cross_rig/`.
- **Code:** commit `224ca5d`, run unmodified from a sparse scratch worktree (`git_dirty: false`).
  `experiments/xrig_eval.py`, `rigs.py`, `_common.py`, `metrics.py`, `cross_dataset.py`,
  `mendeley.py` and `Model_F/` are byte-identical at `224ca5d` and the integration HEAD.
- **Command:** `LEAKNET_OUT=<scratch> python experiments/xrig_eval.py --ckpt
  xrig_sheffield_fold0_seed0.pt xrig_sheffield_fold1_seed0.pt xrig_sheffield_fold2_seed0.pt`
  (defaults: `--n-boot 2000 --seed 0`).
- **Environment:** Python 3.13.1, torch 2.13.0+cpu (CPU), numpy 2.5.1, scikit-learn 1.9.0,
  scipy 1.18.0, pandas 3.0.5. The original runs used Python 3.12.10, torch 2.7.1+cu118 on an
  RTX 3060. Their numpy/sklearn versions were not recorded.
- **Checkpoints:** all 12 `models/xrig_*.pt` match their Git LFS SHA-256 object IDs.
- **Input:** `cache_xrig/sheffield.npz`, SHA-256 `2c80eecd…6fc3b`. It was built on 4 Oct 23:48,
  after the V2 runs. The per-window labels, groups, streams and metadata are identical to the
  committed scores files. The RMS and logistic-regression scores match exactly, so the window
  data is identical too.

## What ran

| Checkpoint | Outcome |
|---|---|
| `xrig_sheffield_fold0_seed0` | Completed |
| `xrig_sheffield_fold1_seed0` | Completed |
| `xrig_sheffield_fold2_seed0` | **Not completed.** The process was stopped by the host for low system memory before it wrote any output |
| other 9 | Not run (see "Not feasible" and "Not attempted") |

## Comparison with committed results (`comparison/*.json`, made by `harness/compare_rescore.py`)

| | fold0 | fold1 |
|---|---|---|
| Labels / groups / streams / metadata | identical | identical |
| RMS scores | identical (6,600/6,600) | identical (7,725/7,725) |
| Logistic-regression scores | identical | identical |
| Thresholds | Model F and RMS identical; logreg differs by 3e-14 | Model F and RMS identical; logreg differs by 5e-15 |
| Model F logits, max abs difference | 0.0031 (r = 0.99999991) | 0.0021 (r = 0.999999994) |
| Numeric JSON values identical | 141 / 163 | 151 / 163 |
| Largest metric difference | window AUROC 1e-4; CI bound 2e-4; detection-rate CI bound 4e-4; 1 window moved in each Model F confusion matrix | AUROC 5e-5; distance-breakdown AUROC 8e-5 |

All differences are confined to Model F. The likely cause is CPU vs CUDA arithmetic
(TF32 is on by default for convolutions on Ampere GPUs) and torch 2.13 vs 2.7.1. That cause is
inferred and was not tested. No reported conclusion depends on differences of this size.

## Not feasible on this machine

- **Mendeley accelerometer, Branched topology:** raw files absent (`datasets/Accelerometer`
  holds Looped only; local `cache_xrig/mendeley_acc.npz` has 20 of the 40 groups). This blocks:
  the 3 Mendeley within-rig checkpoints, the RMS/logreg baselines of the 3 Mendeley-trained
  cross-rig checkpoints (fitted on Mendeley train groups), and the `mendeley_acc` test set of
  the 3 Sheffield-trained cross-rig checkpoints. Running `xrig_eval.py` anyway would **silently**
  fit the baselines on a subset, so it was not run.

## Not attempted (feasible, stopped for resource reasons)

- Model F only, Mendeley-trained cross-rig checkpoints on Sheffield (`harness/rescore_model_f_only.py`).
- Sheffield-trained cross-rig checkpoints with `--test-rigs mendeley_hyd` (hydrophone raw data is
  present; 122 files copied and hash-verified).
- `xrig_summary.py` re-aggregation. Note: it uses the **newest** `eval_xrig_*.json` per
  checkpoint by file time, so a re-score left in `results/v2_cross_rig/` would silently become its input.

## Note added 17 Oct 2026

The statement above that `xrig_sheffield_fold2_seed0` "was stopped by the host for low system
memory" is **unverified**. The run's console log (`runA_sheffield_within.log` in the scratch
worktree) is 0 bytes because output was buffered, and no Windows Resource-Exhaustion-Detector
event was found for 15–16 Oct. Low system memory is a plausible cause (fold 2 was the third
checkpoint in one process, on a machine with little free RAM), but it has not been shown. The
text above is left as originally written.
