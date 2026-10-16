<#
R2 V2 CPU re-score runner: one checkpoint (or the R3 cache gate) per process, outputs isolated.
Run from any directory; paths are relative to the repository that contains this script.

  .\run_r2.ps1 -Run R0 -Ckpt xrig_sheffield_fold0_seed0.pt -Mode full -ExactRef
  .\run_r2.ps1 -Run R1 -Ckpt xrig_sheffield_fold2_seed0.pt -Mode full
  .\run_r2.ps1 -Run R2 -Ckpt xrig_mendeley_acc_foldx_seed0.pt -Mode modelf_only     # PARTIAL DIAGNOSTIC
  .\run_r2.ps1 -Run R3 -Mode verify_hyd                                             # gate, no model
  .\run_r2.ps1 -Run R3 -Ckpt xrig_sheffield_foldx_seed0.pt -Mode hyd_only
  add -DryRun to run every check without starting Python on a checkpoint or writing anything.

The committed evaluation code is byte-identical to 224ca5d (checked here). xrig_eval.py hard-codes its
output to results/v2_cross_rig/, so new files are MOVED from there into
results/reproduction/2026-10-17_v2_cpu_rescore_R2/<run>/ right after the run. Committed files are never
written. CPU only: CUDA devices are hidden. Prints and returns the verdict.
#>
param(
  [Parameter(Mandatory)][ValidateSet('R0','R1','R2','R3')][string]$Run,
  [string]$Ckpt = "",
  [Parameter(Mandatory)][ValidateSet('full','modelf_only','hyd_only','verify_hyd')][string]$Mode,
  [switch]$ExactRef,
  [string]$Python = "",
  [string]$RepoRoot = "",
  [switch]$DryRun,
  [double]$MinFreeRamGB = 4.0, [double]$MinFreeDiskGB = 3.0, [double]$KillBelowRamGB = 0.75
)
$ErrorActionPreference = 'Stop'
$BASE = '224ca5d380c3b73ce6d82b58de30a8e3bab18296'      # V2 code, checkpoints and results commit
$SHEFFIELD_CACHE_SHA256 = '2c80eecd1485115d78cf1156374093a08ed35532388373ae18cdf4b6b4a6fc3b'
$H    = $PSScriptRoot
$ROOT = $(if ($RepoRoot) { (Resolve-Path $RepoRoot).Path } else { (git -C $H rev-parse --show-toplevel).Trim() })
$R2   = Join-Path $ROOT 'results\reproduction\2026-10-17_v2_cpu_rescore_R2'
$H16  = Join-Path $ROOT 'results\reproduction\2026-10-16_v2_cpu_rescore_ATTEMPT'
$REF_EVAL   = Join-Path $H16 'eval_xrig_sheffield_fold0_seed0_20261016_173232.json'
$REF_SCORES = Join-Path $H16 'scores_xrig_sheffield_fold0_seed0_20261016_173232.npz'
if (-not $Python) { $v = Join-Path $ROOT '.venv\Scripts\python.exe'; $Python = $(if (Test-Path $v) { $v } else { 'python' }) }
$RUN_SRC = @('experiments/xrig_eval.py','experiments/rigs.py','experiments/_common.py','experiments/metrics.py',
             'experiments/cross_dataset.py','experiments/mendeley.py','experiments/public_data.py',
             'Model_F/augment_f.py','Model_F/bank_f.py','Model_F/train_f.py','Model_F/xrig_train.py','model_C/model.py')
$stem = $(if ($Ckpt) { [IO.Path]::GetFileNameWithoutExtension($Ckpt) } else { 'mendeley_hyd_cache' })
function AvailGB { (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue / 1024 }
function Sha([string]$p) { (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() }
function Q([string]$a) { if ($a -match '\s') { '"' + $a + '"' } else { $a } }
function CommittedV2State {
  $files = @(git ls-files 'results/v2_cross_rig/eval_xrig_*.json')
  $changed = @($files | Where-Object { (git hash-object -- $_) -ne (git rev-parse "HEAD:$_") -or (git rev-parse "HEAD:$_") -ne (git rev-parse "${BASE}:$_") })
  [ordered]@{ n_files = $files.Count; changed = $changed
              tracked_changes = @(git status --porcelain --untracked-files=no -- results/v2_cross_rig) }
}

Push-Location $ROOT
try {
  # ---------- preflight: collect every failure; a real run aborts on any
  $fail = @()
  $ram = AvailGB; $disk = (Get-Item $ROOT).PSDrive.Free / 1GB
  if ($ram -lt $MinFreeRamGB)  { $fail += "available RAM $([math]::Round($ram,2)) GB < $MinFreeRamGB GB" }
  if ($disk -lt $MinFreeDiskGB) { $fail += "free disk $([math]::Round($disk,2)) GB < $MinFreeDiskGB GB" }
  git cat-file -e "${BASE}^{commit}" 2>$null; if ($LASTEXITCODE) { $fail += "commit $BASE not available" }
  git diff --quiet $BASE HEAD -- @RUN_SRC 'models/xrig_*.pt' 'results/v2_cross_rig/eval_xrig_*.json' 'results/v2_cross_rig/scores_xrig_*.npz' 'results/v2_cross_rig/xrig_*.json'
  if ($LASTEXITCODE) { $fail += "run code / checkpoints / committed V2 results differ from $BASE" }
  if (git status --porcelain --untracked-files=no) { $fail += "worktree has tracked changes" }
  $pre = CommittedV2State
  if ($pre.n_files -ne 12 -or $pre.changed.Count -or $pre.tracked_changes.Count) { $fail += "committed V2 eval JSON not as committed" }
  foreach ($f in $RUN_SRC) { if (-not (Test-Path $f)) { $fail += "missing source $f" } }
  foreach ($f in @("$H\compare_r2.py","$H\verify_hyd_cache.py","$H16\harness\rescore_model_f_only.py")) { if (-not (Test-Path $f)) { $fail += "missing harness $f" } }
  if ($Ckpt) {
    $ptr = (git show "HEAD:models/$Ckpt") -join "`n"
    $oid = $(if ($ptr -match 'oid sha256:([0-9a-f]{64})') { $Matches[1] } else { '' })
    if (-not (Test-Path "models\$Ckpt")) { $fail += "missing checkpoint models\$Ckpt (git lfs pull)" }
    elseif ((Sha "models\$Ckpt") -ne $oid) { $fail += "models\$Ckpt does not match its LFS oid (LFS pointer not smudged?)" }
    foreach ($f in @("results\v2_cross_rig\$stem.json","results\v2_cross_rig\eval_$stem.json","results\v2_cross_rig\scores_$stem.npz")) { if (-not (Test-Path $f)) { $fail += "missing $f" } }
  }
  $needSheffield = $Mode -ne 'verify_hyd'
  if ($needSheffield) {
    if (-not (Test-Path 'cache_xrig\sheffield.npz')) { $fail += "missing cache_xrig\sheffield.npz (transfer it; do not rebuild)" }
    elseif ((Sha 'cache_xrig\sheffield.npz') -ne $SHEFFIELD_CACHE_SHA256) { $fail += "cache_xrig\sheffield.npz hash differs from the 16 Oct input" }
  }
  switch ($Mode) {
    'full'        { if ($stem -notlike 'xrig_sheffield_fold[0-2]_*') { $fail += "full mode only for Sheffield within-rig checkpoints" } }
    'modelf_only' { if ($stem -notlike 'xrig_mendeley_acc_foldx_*')  { $fail += "modelf_only is for Mendeley-trained cross-rig checkpoints" } }
    'verify_hyd'  { if (-not (Test-Path 'datasets\Hydrophone\Hydrophone')) { $fail += "missing datasets\Hydrophone\Hydrophone" } }
    'hyd_only'    { if ($stem -notlike 'xrig_sheffield_foldx_*') { $fail += "hyd_only is for Sheffield-trained cross-rig checkpoints" }
                    $g = Get-ChildItem $R2 -Recurse -Filter hyd_cache_gate.json -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
                    if (-not $g) { $fail += "R3 cache gate has not been run" }
                    else { $gj = Get-Content $g.FullName -Raw | ConvertFrom-Json
                           if ($gj.gate -ne 'PASS') { $fail += "R3 cache gate did not pass" }
                           elseif (-not (Test-Path 'cache_xrig\mendeley_hyd.npz') -or (Sha 'cache_xrig\mendeley_hyd.npz') -ne $gj.cache_sha256) { $fail += "hyd cache changed since the gate" } } }
  }
  if ($ExactRef -and -not ((Test-Path $REF_EVAL) -and (Test-Path $REF_SCORES))) { $fail += "16 Oct reference output missing" }
  $env:CUDA_VISIBLE_DEVICES = '-1'
  # same rule as experiments/_common.get_device(), without importing _common (it creates plots/)
  $dev = "$(& $Python -c "import torch;print('cuda' if torch.cuda.is_available() else 'cpu')" 2>$null)"
  if ($LASTEXITCODE -or $dev.Trim() -ne 'cpu') { $fail += "device check failed or not CPU (got '$dev')" }
  if ($DryRun) {
    Write-Host "[$Run DRY RUN] $stem $Mode : $(if ($fail.Count) { 'WOULD NOT START' } else { 'all preflight checks pass' })"
    $fail | ForEach-Object { Write-Host "  - $_" }
    Remove-Item Env:CUDA_VISIBLE_DEVICES
    return $(if ($fail.Count) { 'PREFLIGHT_FAIL' } else { 'PREFLIGHT_OK' })
  }
  if ($fail.Count) { Remove-Item Env:CUDA_VISIBLE_DEVICES; throw "PREFLIGHT FAILED: $($fail -join '; ')" }

  $out = Join-Path $R2 ("{0}_{1}_{2}_{3}" -f $Run, $stem, $Mode, (Get-Date -Format 'yyyyMMdd_HHmmss'))
  New-Item -ItemType Directory -Force "$out\logs","$out\leaknet_out" | Out-Null

  # ---------- manifest (hashes BEFORE the run)
  $label = switch ($Mode) { 'modelf_only' { 'PARTIAL DIAGNOSTIC: Model F only; RMS/logreg baselines not refitted, baseline evaluation NOT reproduced' }
                            'hyd_only'    { 'mendeley_hyd test set only; mendeley_acc test set not run (Branched accelerometer data absent)' }
                            'verify_hyd'  { 'R3 gate: rebuilt hydrophone cache vs committed score files; no model run' }
                            default       { 'full xrig_eval.py, unmodified' } }
  $inputs = $RUN_SRC + @(Get-ChildItem cache_xrig\*.npz -ErrorAction SilentlyContinue | ForEach-Object { "cache_xrig/$($_.Name)" })
  if ($Ckpt) { $inputs += @("models/$Ckpt","results/v2_cross_rig/$stem.json","results/v2_cross_rig/eval_$stem.json","results/v2_cross_rig/scores_$stem.npz") }
  if ($ExactRef) { $inputs += @($REF_EVAL.Substring($ROOT.Length+1), $REF_SCORES.Substring($ROOT.Length+1)) }
  $os = Get-CimInstance Win32_OperatingSystem
  $man = [ordered]@{
    run = $Run; label = $label; checkpoint = $Ckpt; mode = $Mode; started = (Get-Date -Format o)
    git_head = (git rev-parse HEAD); base_commit = $BASE; python_exe_name = (Split-Path $Python -Leaf)
    python = "$(& $Python --version)"
    packages = "$(& $Python -c "import torch,numpy,sklearn,scipy,pandas;print('torch',torch.__version__,'numpy',numpy.__version__,'sklearn',sklearn.__version__,'scipy',scipy.__version__,'pandas',pandas.__version__)")"
    torch_threads = "$(& $Python -c "import torch;print(torch.get_num_threads())")"
    device = 'cpu (CUDA_VISIBLE_DEVICES=-1)'
    cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name; logical_cpus = [Environment]::ProcessorCount
    ram_total_gb = [math]::Round($os.TotalVisibleMemorySize/1MB,1); os = "$($os.Caption) $($os.Version)"
    available_ram_gb_at_start = [math]::Round($ram,2); free_disk_gb_at_start = [math]::Round($disk,2)
    committed_v2_before = $pre; input_sha256 = [ordered]@{}
  }
  foreach ($f in $inputs) { if (Test-Path $f) { $man.input_sha256[$f] = Sha $f } }
  & $Python -m pip freeze | Set-Content -Encoding utf8 "$out\pip_freeze.txt"
  & $Python -c "import torch;print(torch.__config__.show())" | Set-Content -Encoding utf8 "$out\torch_config.txt"
  $before = @(Get-ChildItem results\v2_cross_rig -File | ForEach-Object Name)

  # ---------- run (unbuffered; sample memory; stop safely if the system runs short)
  $env:LEAKNET_OUT = "$out\leaknet_out"; $env:PYTHONUNBUFFERED = '1'
  $argv = switch ($Mode) {
    'full'        { @('-u','experiments\xrig_eval.py','--ckpt',$Ckpt) }
    'hyd_only'    { @('-u','experiments\xrig_eval.py','--ckpt',$Ckpt,'--test-rigs','mendeley_hyd') }
    'modelf_only' { @('-u',"$H16\harness\rescore_model_f_only.py",$out,$Ckpt) }
    'verify_hyd'  { @('-u',"$H\verify_hyd_cache.py","$out\hyd_cache_gate.json") }
  }
  $p = Start-Process $Python -ArgumentList ($argv | ForEach-Object { Q $_ }) -NoNewWindow -PassThru `
         -RedirectStandardOutput "$out\logs\stdout.log" -RedirectStandardError "$out\logs\stderr.log"
  $null = $p.Handle   # PS 5.1: without this, ExitCode is $null after exit
  $peak = 0; $minAvail = 1e9; $killed = $false
  while (-not $p.HasExited) {
    try { $p.Refresh(); $peak = [math]::Max($peak, $p.PeakWorkingSet64) } catch {}
    $av = AvailGB; $minAvail = [math]::Min($minAvail, $av)
    if ($av -lt $KillBelowRamGB) { Stop-Process -Id $p.Id -Force; $killed = $true; break }
    Start-Sleep -Seconds 2
  }
  $p.WaitForExit()
  Remove-Item Env:LEAKNET_OUT, Env:PYTHONUNBUFFERED, Env:CUDA_VISIBLE_DEVICES
  $man.finished = (Get-Date -Format o); $man.exit_code = $p.ExitCode; $man.stopped_for_low_memory = $killed
  $man.peak_working_set_mb = [math]::Round($peak/1MB); $man.min_available_ram_gb_during_run = [math]::Round($minAvail,2)

  # ---------- move new outputs out of results/v2_cross_rig
  $moved = @()
  foreach ($f in @(Get-ChildItem results\v2_cross_rig -File | Where-Object { $before -notcontains $_.Name })) { Move-Item $f.FullName $out; $moved += $f.Name }
  $man.moved_from_results_v2_cross_rig = $moved

  # ---------- verdict under the fixed rules
  $verdict = $(if ($killed) { 'STOPPED_LOW_MEMORY' } elseif ($p.ExitCode -ne 0) { 'FAILED' } else { 'NO_COMPARISON' })
  if ($Mode -eq 'verify_hyd' -and -not $killed) { $verdict = $(if ($p.ExitCode -eq 0) { 'GATE_PASS' } else { 'GATE_FAIL' }) }
  if ($Ckpt -and $p.ExitCode -eq 0 -and -not $killed) {
    $ne = Get-ChildItem $out -File | Where-Object { $_.Name -like "eval_$stem*" -or $_.Name -like "rescore_eval_$stem*" } | Select-Object -First 1
    $ns = Get-ChildItem $out -File | Where-Object { $_.Name -like "scores_$stem*" -or $_.Name -like "rescore_scores_$stem*" } | Select-Object -First 1
    if ($ne -and $ns) {
      $cargs = @("$H\compare_r2.py","results\v2_cross_rig\eval_$stem.json",$ne.FullName,"results\v2_cross_rig\scores_$stem.npz",$ns.FullName,"$out\comparison.json","--label",$label)
      if ($ExactRef) { $cargs += @("--exact-ref-eval",$REF_EVAL,"--exact-ref-scores",$REF_SCORES) }
      & $Python @cargs | Set-Content -Encoding utf8 "$out\logs\comparison.log"
      $verdict = (Get-Content "$out\comparison.json" -Raw | ConvertFrom-Json).verdict
    }
  }

  # ---------- committed V2 files must be unchanged
  $post = CommittedV2State; $man.committed_v2_after = $post
  if ($post.changed.Count -or $post.tracked_changes.Count) { $verdict = 'INTEGRITY_FAIL' }
  $man.verdict = $verdict
  $man.output_sha256 = [ordered]@{}
  Get-ChildItem $out -File -Recurse | Where-Object { $_.Name -ne 'manifest.json' } |
    ForEach-Object { $man.output_sha256[$_.FullName.Substring($out.Length+1)] = Sha $_.FullName }
  $man | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 "$out\manifest.json"
  Write-Host "[$Run] $stem $Mode -> $verdict  exit=$($p.ExitCode)  peakWS=$($man.peak_working_set_mb) MB  minAvail=$($man.min_available_ram_gb_during_run) GB"
  Write-Host "      output: $out"
  return $verdict
}
finally { Pop-Location }
