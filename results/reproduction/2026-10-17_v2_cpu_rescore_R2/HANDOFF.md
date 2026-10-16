# V2 CPU re-score, batch R2: handoff to the compute machine

**Status (17 Oct 2026):** prepared, **not run**. No re-score has been run for this batch on any
machine. The analysis machine did not have the 4 GB of available RAM the protocol requires, so the
batch moves to the compute machine. This folder holds the code and reference data needed to run it.
It contains **no results**.

## Git

| | |
|---|---|
| Branch | `handoff/ryzen-v2-rescore` (remote `origin`) |
| Base | `b1450d0` (`integration/v2-benchmark`). Run code, the 12 `models/xrig_*.pt` and the committed V2 files in `results/v2_cross_rig/` are byte-identical to `224ca5d`, where they were committed. `run_r2.ps1` checks this before every run. |
| Handoff commit | the single commit on top of `b1450d0` that adds `results/reproduction/` (see `git log -1`) |

Added files only, all under `results/reproduction/`:
- `2026-10-16_v2_cpu_rescore_ATTEMPT/`: the 16 Oct partial attempt, copied byte for byte. It contains the R0
  reference outputs, the committed-vs-re-score comparisons, and the R2 harness `harness/rescore_model_f_only.py`.
  The README ends with a dated note (17 Oct): the cause of the fold‑2 interruption is unverified.
- `2026-10-17_v2_cpu_rescore_R2/harness/`: `run_r2.ps1` (one run), `run_batch_r2.ps1` (whole batch with gates),
  `compare_r2.py` (fixed comparison rules), `verify_hyd_cache.py` (R3 gate).
- `2026-10-17_v2_cpu_rescore_R2/inputs/`: SHA-256 of every input outside git, plus the reference environment.

## On the compute machine

```powershell
# in an existing clone of the repository (any path)
git fetch origin handoff/ryzen-v2-rescore
$env:GIT_LFS_SKIP_SMUDGE = "1"          # avoids the 4.2 GB cache_f/ LFS download
git worktree add ..\SJWP_Research_r2 -b handoff/ryzen-v2-rescore origin/handoff/ryzen-v2-rescore
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd ..\SJWP_Research_r2
git lfs pull --include="models/xrig_*.pt"     # 12 checkpoints, about 119 MB
git log --oneline -2                          # handoff commit on top of b1450d0
git status --short                            # must be empty
```

If no clone exists yet: `git clone --branch handoff/ryzen-v2-rescore <origin URL> SJWP_Research_r2`, with
`GIT_LFS_SKIP_SMUDGE=1` set, then the same `git lfs pull`.

### Inputs that git does not carry

| Input | Place at | Needed by | How to obtain | Check |
|---|---|---|---|---|
| `sheffield.npz` | `cache_xrig\sheffield.npz` | R0–R3 | Copy the file used on 16 Oct (144,297,980 bytes) by private transfer. **Do not rebuild it**: a rebuild is a different input. | SHA-256 `2c80eecd…6fc3b` (`inputs/runtime_inputs_sha256.txt`); the runner refuses any other |
| Mendeley hydrophone raw files (122) | `datasets\Hydrophone\Hydrophone\` | R3 only | The Mendeley testbed dataset (DOI noted in `docs/VERSION2_RESEARCH_PROGRAM.md`), or a private copy. Its licence is not yet recorded, so **do not commit it**. | `inputs/hydrophone_raw_sha256.txt`, then the R3 gate |
| Python environment | `.venv\` or `-Python <path>` | all | Not provided. Record it independently (below). | the runner writes `pip_freeze.txt` and `torch_config.txt` per run |

Not needed and not to be used: `cache_xrig\mendeley_acc.npz` (only 20 of the 40 groups), the Mendeley
accelerometer data, and `cache_f\`.

### Environment

- The **original V2 results** used Python 3.12.10, torch 2.7.1+cu118 and an NVIDIA RTX 3060. Their numpy and
  scikit-learn versions were not recorded. **That environment has not been reproduced on any machine.**
- The **16 Oct reference outputs** (R0 target) used the Intel CPU environment in
  `inputs/env_intel_cpu_rescore_2026-10-16_pip_freeze.txt`: Python 3.13.1, torch 2.13.0+cpu, numpy 2.5.1,
  scikit-learn 1.9.0, scipy 1.18.0, pandas 3.0.5. `psutil` is not used by this workflow.
- The batch is **CPU only**. The runner sets `CUDA_VISIBLE_DEVICES=-1` and refuses to start unless torch then
  reports CPU.
- **R0 is expected to be the hardest gate on a different machine.** The 16 Oct outputs came from an Intel CPU.
  Even with identical package versions, a different CPU can give slightly different floating-point results,
  so R0 may fail its exact-match rule on this machine.
  - If R0 fails, the batch stops, as the protocol requires. Record the failure as a discrepancy.
  - Do not edit the rules or the reference. Any protocol change is the students' decision and must be written
    down before running again.
  - No cause (CPU, GPU, torch version) has been tested.

### Preflight (before R0 and repeated by the runner before every step)

```powershell
(Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue / 1024   # must be >= 4
(Get-Item .).PSDrive.Free / 1GB                                                  # must be >= 3
.\results\reproduction\2026-10-17_v2_cpu_rescore_R2\harness\run_batch_r2.ps1 -DryRun   # every check, nothing runs
```

The dry run must print `all preflight checks pass` for each step, except that the R3 `hyd_only` steps
cannot pass until the R3 gate has actually run. The checks are:
- RAM and disk;
- worktree clean;
- run code, checkpoints and committed V2 files identical to `224ca5d`;
- the 12 committed eval JSONs unchanged;
- each checkpoint matches its LFS oid;
- the Sheffield cache hash;
- device is CPU.

## Running

```powershell
.\results\reproduction\2026-10-17_v2_cpu_rescore_R2\harness\run_batch_r2.ps1      # optional: -Python <path>
```

Gating, as approved:
1. **R0**: Sheffield fold 0, the determinism control. It must meet every fixed rule **and** be bit-identical
   (`max_abs_diff = 0`) to the 16 Oct CPU output. If it fails, stop; R1–R3 are not started.
2. **R1**: Sheffield fold 2.
3. **R2**: Model F only on `xrig_mendeley_acc_foldx_seed0/1/2` against Sheffield. Every R2 result is a
   **PARTIAL DIAGNOSTIC**: the RMS and logistic-regression baselines are not refitted, so the baseline
   evaluation is **not** reproduced.
4. **R3**: `verify_hyd_cache.py` builds (or loads) `cache_xrig\mendeley_hyd.npz` and requires its labels,
   groups, streams and metadata to match all three committed score files exactly. Only then do
   `xrig_sheffield_foldx_seed0/1/2` run with `--test-rigs mendeley_hyd`.

The batch stops at the first step that is not `PASS` / `GATE_PASS`, or if any preflight fails during the
batch. Each step is one process. A step is killed safely if available RAM falls below 0.75 GB; its verdict
is then `STOPPED_LOW_MEMORY`.

**Fixed comparison rules** (`compare_r2.py`, fixed 17 Oct before any R2 run):
- labels, groups, streams and metadata identical;
- RMS and logistic-regression scores identical (any difference is recorded);
- Model F: max absolute error, max relative error, Pearson r, and prediction changes at the committed
  thresholds are reported;
- every AUROC, AUROC CI bound and group AUROC within 1e-3 of the committed value;
- R0 only: bit-identical to the 16 Oct output.

A failed rule is a `DISCREPANCY`: investigate it, and never accept or overwrite it silently.

## Outputs

Each run writes only `results\reproduction\2026-10-17_v2_cpu_rescore_R2\<Run>_<checkpoint>_<mode>_<time>\`:
`manifest.json` (input and output SHA-256, versions, CPU, RAM, peak memory, verdict), `comparison.json`,
the eval JSON and scores, `logs\`, `pip_freeze.txt`, `torch_config.txt` and `leaknet_out\runs\` (run record).
`xrig_eval.py` first writes into `results\v2_cross_rig\`, and the runner moves those new files out
immediately. Never edit, overwrite or delete committed files.

**Do not:**
- run `experiments\xrig_summary.py` in this worktree. It reads the newest `eval_xrig_*.json`
  in `results\v2_cross_rig\` and would silently use a re-score;
- regenerate the data book;
- commit or push outputs before they are reviewed.

## Still blocked (not part of this batch)

The Mendeley **Branched** accelerometer recordings are missing; the local cache has 20 of 40 groups. That blocks:
- the 3 Mendeley within-rig checkpoints;
- the baselines of the 3 Mendeley-trained cross-rig checkpoints;
- the `mendeley_acc` test set of the 3 Sheffield-trained checkpoints;
- re-aggregating all 12 checkpoints with `xrig_summary.py`.

Completing this batch therefore does **not** reproduce V2 in full.
