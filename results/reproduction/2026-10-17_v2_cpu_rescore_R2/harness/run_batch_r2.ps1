<#
Approved R2 batch in order, stopping at the first result that is not a pass:
  R0  Sheffield fold 0 (determinism control; must be bit-identical to the 16 Oct CPU output)
  R1  Sheffield fold 2
  R2  Model F only, 3 Mendeley-trained cross-rig checkpoints   (PARTIAL DIAGNOSTIC)
  R3  hydrophone cache gate, then 3 Sheffield-trained checkpoints on mendeley_hyd
Each step re-runs the full preflight (>= 4 GB available RAM, >= 3 GB disk, committed files unchanged).

  .\run_batch_r2.ps1 [-Python <path>] [-DryRun] [-From R1]
#>
param([string]$Python = "", [switch]$DryRun, [ValidateSet('R0','R1','R2','R3')][string]$From = 'R0')
$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'run_r2.ps1'
$steps = @(
  @{ Run='R0'; Mode='full';        Ckpt='xrig_sheffield_fold0_seed0.pt'; ExactRef=$true },
  @{ Run='R1'; Mode='full';        Ckpt='xrig_sheffield_fold2_seed0.pt' },
  @{ Run='R2'; Mode='modelf_only'; Ckpt='xrig_mendeley_acc_foldx_seed0.pt' },
  @{ Run='R2'; Mode='modelf_only'; Ckpt='xrig_mendeley_acc_foldx_seed1.pt' },
  @{ Run='R2'; Mode='modelf_only'; Ckpt='xrig_mendeley_acc_foldx_seed2.pt' },
  @{ Run='R3'; Mode='verify_hyd';  Ckpt='' },
  @{ Run='R3'; Mode='hyd_only';    Ckpt='xrig_sheffield_foldx_seed0.pt' },
  @{ Run='R3'; Mode='hyd_only';    Ckpt='xrig_sheffield_foldx_seed1.pt' },
  @{ Run='R3'; Mode='hyd_only';    Ckpt='xrig_sheffield_foldx_seed2.pt' }
)
$started = $false
foreach ($s in $steps) {
  if ($s.Run -eq $From) { $started = $true }
  if (-not $started) { continue }
  $a = @{ Run = $s.Run; Mode = $s.Mode }
  if ($s.Ckpt) { $a.Ckpt = $s.Ckpt }
  if ($s.ExactRef) { $a.ExactRef = $true }
  if ($Python) { $a.Python = $Python }
  if ($DryRun) { $a.DryRun = $true }
  try { $v = @(& $runner @a)[-1] } catch { Write-Host "STOP at $($s.Run) $($s.Ckpt): $($_.Exception.Message)"; exit 1 }
  $ok = $(if ($DryRun) { $v -eq 'PREFLIGHT_OK' } else { $v -eq 'PASS' -or $v -eq 'GATE_PASS' })
  if (-not $ok) {
    if ($DryRun) { Write-Host "(dry run: continuing to show later checks)"; continue }
    Write-Host "STOP: $($s.Run) $($s.Mode) $($s.Ckpt) returned $v. Later runs not started. Investigate before continuing."
    exit 1
  }
}
Write-Host "Batch finished: every step passed its fixed criteria."
