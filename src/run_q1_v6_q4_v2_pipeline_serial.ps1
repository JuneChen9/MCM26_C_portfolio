# Serial pipeline for the portfolio version of the MCM project.
# It orchestrates Q1 reconstruction, Q4 evaluation, and optional sweeps.
# PowerShell 5.1 compatible


param(
  [Parameter(Mandatory=$true)][string]$Data,
  [Parameter(Mandatory=$true)][string]$RootOut,

  [string]$Q1Script = ".\q1_hb_mrsp_rchbf_v6_nanfix_SA_fixed.py",
  [string]$Q4Script = ".\q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA_fixed.py",

  # -------- switches --------
  [int]$RunSmoke = 0,
  [int]$RunFull  = 1,
  [int]$RunSweep = 0,

  # -------- FULL (unified "paper mouth") --------
  # defaults are EXACTLY your requested full口径
  [int]$Draws  = 500,
  [int]$Tune   = 500,
  [int]$Chains = 4,
  [int]$Cores  = 4,
  [double]$TargetAccept = 0.99,
  [int]$MaxTreedepth = 15,
  [int]$RunRollingEval = 1,
  [int]$RunCrossSeason = 1,

  # -------- SMOKE (fast sanity check; not for paper evidence) --------
  [int]$SmokeDraws  = 60,
  [int]$SmokeTune   = 60,
  [int]$SmokeChains = 2,
  [int]$SmokeCores  = 2,
  [double]$SmokeTargetAccept = 0.95,
  [int]$SmokeMaxTreedepth = 12,
  [int]$SmokeRollingEval = 0,
  [int]$SmokeCrossSeason = 0,

  # -------- Q4 common knobs --------
  [ValidateSet("era","unified_percent","unified_rank")][string]$Q4System = "era",
  [double]$Q4MinObsRate = 0.70,
  [int]$Deterministic = 1,

  # -------- Q4 v2 knobs (legacy) --------
  [ValidateSet("adaptive","fixed","q1_lambda")][string]$WJSource = "adaptive",
  [double]$WJFixed = 0.55,

  # -------- Q4 v5 knobs --------
  [double]$WJMin = 0.35,
  [double]$WJMax = 0.75,
  [double]$PopGamma = 0.65,
  [ValidateSet("raw","minmax")][string]$DangerNorm = "raw",
  [double]$WJFuseCap = 0.45,
  [ValidateSet("always","zgap","gap","jdiff")][string]$JudgeSaveTrigger = "zgap",
  [double]$JudgeSaveZdelta = 1.0,
  [double]$JudgeSaveGapThr = 0.35,
  [double]$JudgeSaveJdiffThr = 5.0,
  [double]$JudgeSaveDelta = 3.0,
  [double]$TauJ = 1.0,

  # -------- Q4 flavor selection --------
  [ValidateSet("auto","v2","v5")][string]$Q4Flavor = "auto",

  # -------- sweep --------
  [Alias("SweepPlan")][string]$SweepPlanJson = "",
  [string]$BaselineQ1Out = "",   # required for q4_only experiments

  # -------- notify passthrough --------
  [int]$NotifyEmail = 1,
  [int]$NotifyWebhook = 0,
  [string]$NotifyMode = "webhook",
  [int]$NotifyTimeout = 8,
  [int]$NotifyLocal = 1,

  # -------- file exists policy --------
  [ValidateSet("Skip","Overwrite","Error")][string]$IfExists = "Skip"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"


function Ensure-Dir([string]$p) {
  if (-not (Test-Path $p)) { New-Item -ItemType Directory -Force -Path $p | Out-Null }
}

function Handle-Dir([string]$p, [string]$policy) {
  if (Test-Path $p) {
    if ($policy -eq "Skip") { return $false }       # indicates "skip this job"
    if ($policy -eq "Overwrite") { Remove-Item -Recurse -Force $p }
    if ($policy -eq "Error") { throw "Path exists: $p" }
  }
  Ensure-Dir $p
  return $true
}


function Clean-ArgList {
  param([AllowNull()][object[]]$a)

  # Remove null/empty elements; flatten one level; coerce everything to string for Start-Process safety (PS 5.1)
  if ($null -eq $a) { return @() }

  $flat = @()
  foreach ($x in $a) {
    if ($null -eq $x) { continue }
    if (($x -is [System.Array]) -and -not ($x -is [string])) {
      foreach ($y in $x) { $flat += $y }
    } else {
      $flat += $x
    }
  }

  $out = @()
  foreach ($x in $flat) {
    if ($null -eq $x) { continue }
    $s = [string]$x
    if ([string]::IsNullOrWhiteSpace($s)) { continue }
    $out += $s
  }
  return $out
}

function Run-Python {
  param(
    [Parameter(Mandatory=$true)][string]$Title,
    [Parameter(Mandatory=$true)][AllowNull()][object[]]$ArgList,
    [Parameter(Mandatory=$true)][string]$StdoutPath,
    [Parameter(Mandatory=$true)][string]$StderrPath,
    [Parameter(Mandatory=$true)][string]$MetaLogPath
  )

  # IMPORTANT: use named arg to preserve empty-array input (positional would pass "no args")
  $Args2 = Clean-ArgList -a $ArgList
  $ts  = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")

  if ($Args2.Count -eq 0) {
    $raw = ""
    if ($null -eq $ArgList) {
      $raw = "<null>"
    } elseif ($ArgList.Count -eq 0) {
      $raw = "<empty>"
    } else {
      $raw = ($ArgList | ForEach-Object { if ($null -eq $_) { "<null>" } else { "'" + ([string]$_) + "'" } }) -join ", "
    }
    $msg = "[$ts] ${Title}: ArgumentList empty after cleaning. RawArgs=$raw"
    $msg | Out-File -FilePath $MetaLogPath -Encoding utf8 -Append
    throw $msg
  }

  $cmd = "python " + ($Args2 -join " ")
  $meta = "[$ts] $Title`n$cmd`nstdout: $StdoutPath`nstderr: $StderrPath`n"
  $meta | Out-File -FilePath $MetaLogPath -Encoding utf8 -Append

  if (Test-Path $StdoutPath) { Remove-Item -Force $StdoutPath }
  if (Test-Path $StderrPath) { Remove-Item -Force $StderrPath }

  Write-Host "---- $Title ----"
  Write-Host $cmd

  $p = Start-Process -FilePath "python" -ArgumentList $Args2 -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $StdoutPath -RedirectStandardError $StderrPath

  if ($p.ExitCode -ne 0) {
    throw "$Title failed (exit=$($p.ExitCode)). See:`n  $StdoutPath`n  $StderrPath"
  }
  Write-Host "$Title OK`n"
}

function Get-JsonProp($obj, [string]$name) {
  if ($null -eq $obj) { return $null }
  $p = $obj.PSObject.Properties[$name]
  if ($null -eq $p) { return $null }
  return $p.Value
}

function Read-Q4Summary([string]$Q4OutDir) {
  # Try a few common summary names; return hashtable or $null
  $candidates = @(
    (Join-Path $Q4OutDir "q4_v5_sa_summary.json"),
    (Join-Path $Q4OutDir "q4_v2_summary.json"),
    (Join-Path $Q4OutDir "q4_summary.json"),
    (Join-Path $Q4OutDir "summary.json")
  )
  foreach ($p in $candidates) {
    if (Test-Path $p) {
      try {
        $obj = Get-Content $p -Raw | ConvertFrom-Json
        return @{ path=$p; obj=$obj }
      } catch {
        return $null
      }
    }
  }
  return $null
}

function Append-CSVRow([string]$CsvPath, [hashtable]$Row) {
  $exists = Test-Path $CsvPath
  $psobj = New-Object PSObject -Property $Row
  if (-not $exists) {
    $psobj | Export-Csv -Path $CsvPath -NoTypeInformation -Encoding UTF8
  } else {
    $psobj | Export-Csv -Path $CsvPath -NoTypeInformation -Encoding UTF8 -Append
  }
}

function Detect-Q4Flavor([string]$ScriptPath) {
  if ($Q4Flavor -ne "auto") { return $Q4Flavor }
  if (-not (Test-Path $ScriptPath)) { return "v2" }
  try {
    $txt = Get-Content $ScriptPath -Raw
    if ($txt -match "\\-\\-wj_min" -or $txt -match "wj_min_list" -or $txt -match "notify_webhook") {
      return "v5"
    }
  } catch {
    return "v2"
  }
  return "v2"
}

# ----------------- run dir -----------------
$RunId  = "run_" + (Get-Date).ToString("yyyyMMdd_HHmmss")
$RunDir = Join-Path $RootOut $RunId
Ensure-Dir $RunDir

$MetaLog = Join-Path $RunDir "pipeline_meta.log"
"Pipeline started: $RunId`nData: $Data`nRootOut: $RootOut`nQ1: $Q1Script`nQ4: $Q4Script`n" | Out-File -FilePath $MetaLog -Encoding utf8

$Q4FlavorUsed = Detect-Q4Flavor -ScriptPath $Q4Script
"Q4Flavor = $Q4FlavorUsed`n" | Out-File -FilePath $MetaLog -Encoding utf8 -Append

# ----------------- helper: build args -----------------
function Build-Q1Args(
  [string]$OutDir,
  [int]$D, [int]$T, [int]$Ch, [int]$Co,
  [double]$TA, [int]$MTD,
  [int]$Rolling, [int]$Cross,
  [hashtable]$Extra
) {
  $a = @(
    $Q1Script,
    "--data", $Data,
    "--outdir", $OutDir,
    "--draws", "$D",
    "--tune", "$T",
    "--chains", "$Ch",
    "--cores", "$Co",
    "--target_accept", "$TA",
    "--max_treedepth", "$MTD",
    "--rolling_eval", "$Rolling",
    "--cross_season", "$Cross",
    "--notify_email", "$NotifyEmail",
    "--notify_mode", $NotifyMode,
    "--notify_timeout", "$NotifyTimeout",
    "--notify_local", "$NotifyLocal"
  )
  if ($null -ne $Extra) {
    foreach ($k in $Extra.Keys) {
      $v = $Extra[$k]
      if ($null -eq $v) { continue }
      if ($v -is [bool]) {
        if ($v) { $a += @($k) }
      } else {
        $a += @($k, "$v")
      }
    }
  }
  return ,$a
}

function Build-Q4ArgsV2(
  [string]$Q1OutDir,
  [string]$OutDir,
  [string]$System,
  [string]$WJSrc,
  [double]$WJFix,
  [double]$MinObs,
  [int]$Det,
  [hashtable]$Extra
) {
  $a = @(
    $Q4Script,
    "--data", $Data,
    "--q1_outdir", $Q1OutDir,
    "--outdir", $OutDir,
    "--system", $System,
    "--wj_source", $WJSrc,
    "--wj_fixed", "$WJFix",
    "--min_obs_rate", "$MinObs",
    "--deterministic", "$Det",
    "--notify_email", "$NotifyEmail",
    "--notify_mode", $NotifyMode,
    "--notify_timeout", "$NotifyTimeout",
    "--notify_local", "$NotifyLocal"
  )
  if ($null -ne $Extra) {
    foreach ($k in $Extra.Keys) {
      $v = $Extra[$k]
      if ($null -eq $v) { continue }
      if ($v -is [bool]) {
        if ($v) { $a += @($k) }
      } else {
        $a += @($k, "$v")
      }
    }
  }
  return ,$a
}

function Build-Q4ArgsV5(
  [string]$Q1OutDir,
  [string]$OutDir,
  [string]$System,
  [double]$WJMin0,
  [double]$WJMax0,
  [double]$PopGamma0,
  [string]$DangerNorm0,
  [double]$MinObs,
  [double]$WJFuseCap0,
  [string]$JudgeSaveTrigger0,
  [double]$JudgeSaveZdelta0,
  [double]$JudgeSaveGapThr0,
  [double]$JudgeSaveJdiffThr0,
  [double]$JudgeSaveDelta0,
  [double]$TauJ0,
  [int]$Det,
  [hashtable]$Extra
) {
  $a = @(
    $Q4Script,
    "--data", $Data,
    "--q1_outdir", $Q1OutDir,
    "--outdir", $OutDir,
    "--system", $System,
    "--wj_min", "$WJMin0",
    "--wj_max", "$WJMax0",
    "--pop_gamma", "$PopGamma0",
    "--danger_norm", $DangerNorm0,
    "--min_obs_rate", "$MinObs",
    "--wj_fuse_cap", "$WJFuseCap0",
    "--judge_save_trigger", $JudgeSaveTrigger0,
    "--judge_save_zdelta", "$JudgeSaveZdelta0",
    "--judge_save_gap_thr", "$JudgeSaveGapThr0",
    "--judge_save_jdiff_thr", "$JudgeSaveJdiffThr0",
    "--judge_save_delta", "$JudgeSaveDelta0",
    "--tauJ", "$TauJ0",
    "--deterministic", "$Det",
    "--notify_webhook", "$NotifyWebhook",
    "--notify_timeout", "$NotifyTimeout",
    "--notify_local", "$NotifyLocal"
  )
  if ($null -ne $Extra) {
    foreach ($k in $Extra.Keys) {
      $v = $Extra[$k]
      if ($null -eq $v) { continue }
      if ($v -is [bool]) {
        if ($v) { $a += @($k) }
      } else {
        $a += @($k, "$v")
      }
    }
  }
  return ,$a
}

# ----------------- SMOKE -----------------
if ($RunSmoke -eq 1) {
  $q1Out = Join-Path $RunDir "q1_smoke"
  $q4Out = Join-Path $RunDir "q4_smoke"

  if (Handle-Dir $q1Out $IfExists) {
    $stdout = Join-Path $q1Out "q1_smoke.stdout.log"
    $stderr = Join-Path $q1Out "q1_smoke.stderr.log"
    $argsQ1 = Build-Q1Args -OutDir $q1Out -D $SmokeDraws -T $SmokeTune -Ch $SmokeChains -Co $SmokeCores `
             -TA $SmokeTargetAccept -MTD $SmokeMaxTreedepth -Rolling $SmokeRollingEval -Cross $SmokeCrossSeason `
             -Extra @{}
    Run-Python -Title "Q1 SMOKE" -ArgList $argsQ1 -StdoutPath $stdout -StderrPath $stderr -MetaLogPath $MetaLog
  } else {
    "Skip existing: $q1Out" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
  }

  if (Handle-Dir $q4Out $IfExists) {
    $stdout = Join-Path $q4Out "q4_smoke.stdout.log"
    $stderr = Join-Path $q4Out "q4_smoke.stderr.log"

    if ($Q4FlavorUsed -eq "v5") {
      $argsQ4 = Build-Q4ArgsV5 -Q1OutDir $q1Out -OutDir $q4Out -System $Q4System -WJMin0 $WJMin -WJMax0 $WJMax `
                -PopGamma0 $PopGamma -DangerNorm0 $DangerNorm -MinObs $Q4MinObsRate -WJFuseCap0 $WJFuseCap `
                -JudgeSaveTrigger0 $JudgeSaveTrigger -JudgeSaveZdelta0 $JudgeSaveZdelta -JudgeSaveGapThr0 $JudgeSaveGapThr `
                -JudgeSaveJdiffThr0 $JudgeSaveJdiffThr -JudgeSaveDelta0 $JudgeSaveDelta -TauJ0 $TauJ -Det $Deterministic -Extra @{}
    } else {
      $argsQ4 = Build-Q4ArgsV2 -Q1OutDir $q1Out -OutDir $q4Out -System $Q4System -WJSrc $WJSource -WJFix $WJFixed `
                -MinObs $Q4MinObsRate -Det $Deterministic -Extra @{}
    }

    Run-Python -Title "Q4 SMOKE" -ArgList $argsQ4 -StdoutPath $stdout -StderrPath $stderr -MetaLogPath $MetaLog
  } else {
    "Skip existing: $q4Out" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
  }
}

# ----------------- FULL -----------------
if ($RunFull -eq 1) {
  $q1Out = Join-Path $RunDir "q1_full"
  $q4Out = Join-Path $RunDir "q4_full"

  if (Handle-Dir $q1Out $IfExists) {
    $stdout = Join-Path $q1Out "q1_full.stdout.log"
    $stderr = Join-Path $q1Out "q1_full.stderr.log"
    $argsQ1 = Build-Q1Args -OutDir $q1Out -D $Draws -T $Tune -Ch $Chains -Co $Cores `
             -TA $TargetAccept -MTD $MaxTreedepth -Rolling $RunRollingEval -Cross $RunCrossSeason `
             -Extra @{}
    Run-Python -Title "Q1 FULL" -ArgList $argsQ1 -StdoutPath $stdout -StderrPath $stderr -MetaLogPath $MetaLog
  } else {
    "Skip existing: $q1Out" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
  }

  if (Handle-Dir $q4Out $IfExists) {
    $stdout = Join-Path $q4Out "q4_full.stdout.log"
    $stderr = Join-Path $q4Out "q4_full.stderr.log"

    if ($Q4FlavorUsed -eq "v5") {
      $argsQ4 = Build-Q4ArgsV5 -Q1OutDir $q1Out -OutDir $q4Out -System $Q4System -WJMin0 $WJMin -WJMax0 $WJMax `
                -PopGamma0 $PopGamma -DangerNorm0 $DangerNorm -MinObs $Q4MinObsRate -WJFuseCap0 $WJFuseCap `
                -JudgeSaveTrigger0 $JudgeSaveTrigger -JudgeSaveZdelta0 $JudgeSaveZdelta -JudgeSaveGapThr0 $JudgeSaveGapThr `
                -JudgeSaveJdiffThr0 $JudgeSaveJdiffThr -JudgeSaveDelta0 $JudgeSaveDelta -TauJ0 $TauJ -Det $Deterministic -Extra @{}
    } else {
      $argsQ4 = Build-Q4ArgsV2 -Q1OutDir $q1Out -OutDir $q4Out -System $Q4System -WJSrc $WJSource -WJFix $WJFixed `
                -MinObs $Q4MinObsRate -Det $Deterministic -Extra @{}
    }

    Run-Python -Title "Q4 FULL" -ArgList $argsQ4 -StdoutPath $stdout -StderrPath $stderr -MetaLogPath $MetaLog
  } else {
    "Skip existing: $q4Out" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
  }
}

# ----------------- SWEEP -----------------
if ($RunSweep -eq 1) {
  if ([string]::IsNullOrWhiteSpace($SweepPlanJson)) {
    throw "RunSweep=1 but -SweepPlanJson/-SweepPlan is empty."
  }
  if (-not (Test-Path $SweepPlanJson)) {
    throw "SweepPlanJson not found: $SweepPlanJson"
  }

  $sweepRoot = Join-Path $RunDir "sensitivity"
  Ensure-Dir $sweepRoot
  $summaryCsv = Join-Path $sweepRoot "sensitivity_summary.csv"
  if ((Test-Path $summaryCsv) -and ($IfExists -eq "Overwrite")) { Remove-Item -Force $summaryCsv }

  $plan = Get-Content $SweepPlanJson -Raw | ConvertFrom-Json
  if ($null -eq (Get-JsonProp $plan "experiments")) { throw "SweepPlanJson must contain 'experiments' array." }

  foreach ($exp in $plan.experiments) {
    $name = [string](Get-JsonProp $exp "name")
    if ([string]::IsNullOrWhiteSpace($name)) { throw "Experiment missing name." }
    $kind = [string](Get-JsonProp $exp "kind")
    if ([string]::IsNullOrWhiteSpace($kind)) { throw "Experiment '$name' missing kind." }

    $expDir = Join-Path $sweepRoot ("exp_" + $name)
    $go = Handle-Dir $expDir $IfExists
    if (-not $go) {
      "Skip existing exp: $expDir" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
      continue
    }

    $t0 = Get-Date

    $q1Dir = Join-Path $expDir "q1"
    $q4Dir = Join-Path $expDir "q4"
    Ensure-Dir $q1Dir
    Ensure-Dir $q4Dir

    # ---- defaults = FULL口径（统一） ----
    $expDraws  = $Draws
    $expTune   = $Tune
    $expChains = $Chains
    $expCores  = $Cores
    $expTA     = $TargetAccept
    $expMTD    = $MaxTreedepth
    $expRolling= $RunRollingEval
    $expCross  = $RunCrossSeason

    $q1Extra = @{}
    $q4Extra = @{}

    $expQ1 = Get-JsonProp $exp "q1"
    if ($null -ne $expQ1) {
      $v = Get-JsonProp $expQ1 "draws";  if ($null -ne $v) { $expDraws  = [int]$v }
      $v = Get-JsonProp $expQ1 "tune";   if ($null -ne $v) { $expTune   = [int]$v }
      $v = Get-JsonProp $expQ1 "chains"; if ($null -ne $v) { $expChains = [int]$v }
      $v = Get-JsonProp $expQ1 "cores";  if ($null -ne $v) { $expCores  = [int]$v }
      $v = Get-JsonProp $expQ1 "target_accept"; if ($null -ne $v) { $expTA = [double]$v }
      $v = Get-JsonProp $expQ1 "max_treedepth"; if ($null -ne $v) { $expMTD = [int]$v }
      $v = Get-JsonProp $expQ1 "rolling_eval";  if ($null -ne $v) { $expRolling = [int]$v }
      $v = Get-JsonProp $expQ1 "cross_season";  if ($null -ne $v) { $expCross = [int]$v }

      $extraObj = Get-JsonProp $expQ1 "extra"
      if ($null -ne $extraObj) {
        foreach ($p in $extraObj.PSObject.Properties) {
          $q1Extra[$p.Name] = $p.Value
        }
      }
    }

    # ---- Q4 defaults from pipeline ----
    $sys   = $Q4System
    $minob = $Q4MinObsRate
    $det   = $Deterministic

    # v2 defaults
    $wjs = $WJSource
    $wjf = $WJFixed

    # v5 defaults
    $wjmin = $WJMin
    $wjmax = $WJMax
    $pg    = $PopGamma
    $dn    = $DangerNorm
    $wcap  = $WJFuseCap
    $js_tr = $JudgeSaveTrigger
    $js_zd = $JudgeSaveZdelta
    $js_gt = $JudgeSaveGapThr
    $js_jt = $JudgeSaveJdiffThr
    $js_dl = $JudgeSaveDelta
    $tauJ0 = $TauJ

    $expQ4 = Get-JsonProp $exp "q4"
    if ($null -ne $expQ4) {
      $v = Get-JsonProp $expQ4 "system"; if ($null -ne $v) { $sys = [string]$v }
      $v = Get-JsonProp $expQ4 "min_obs_rate"; if ($null -ne $v) { $minob = [double]$v }
      $v = Get-JsonProp $expQ4 "deterministic"; if ($null -ne $v) { $det = [int]$v }

      # v2 style (legacy)
      $v = Get-JsonProp $expQ4 "wj_source"; if ($null -ne $v) { $wjs = [string]$v }
      $v = Get-JsonProp $expQ4 "wj_fixed";  if ($null -ne $v) { $wjf = [double]$v }

      # v5 style
      $v = Get-JsonProp $expQ4 "wj_min"; if ($null -ne $v) { $wjmin = [double]$v }
      $v = Get-JsonProp $expQ4 "wj_max"; if ($null -ne $v) { $wjmax = [double]$v }
      $v = Get-JsonProp $expQ4 "pop_gamma"; if ($null -ne $v) { $pg = [double]$v }
      $v = Get-JsonProp $expQ4 "danger_norm"; if ($null -ne $v) { $dn = [string]$v }
      $v = Get-JsonProp $expQ4 "wj_fuse_cap"; if ($null -ne $v) { $wcap = [double]$v }
      $v = Get-JsonProp $expQ4 "judge_save_trigger"; if ($null -ne $v) { $js_tr = [string]$v }
      $v = Get-JsonProp $expQ4 "judge_save_zdelta"; if ($null -ne $v) { $js_zd = [double]$v }
      $v = Get-JsonProp $expQ4 "judge_save_gap_thr"; if ($null -ne $v) { $js_gt = [double]$v }
      $v = Get-JsonProp $expQ4 "judge_save_jdiff_thr"; if ($null -ne $v) { $js_jt = [double]$v }
      $v = Get-JsonProp $expQ4 "judge_save_delta"; if ($null -ne $v) { $js_dl = [double]$v }
      $v = Get-JsonProp $expQ4 "tauJ"; if ($null -ne $v) { $tauJ0 = [double]$v }

      $extraObj = Get-JsonProp $expQ4 "extra"
      if ($null -ne $extraObj) {
        foreach ($p in $extraObj.PSObject.Properties) {
          $q4Extra[$p.Name] = $p.Value
        }
      }
    }

    $q1UsedOut = $q1Dir

    if ($kind -eq "q4_only") {
      if ([string]::IsNullOrWhiteSpace($BaselineQ1Out)) {
        throw "Experiment '$name' is q4_only but -BaselineQ1Out is empty."
      }
      $q1UsedOut = $BaselineQ1Out
      "[$name] q4_only uses BaselineQ1Out: $BaselineQ1Out" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
    }
    elseif ($kind -eq "q1q4") {
      # run Q1 with FULL defaults (or overrides)
      $stdout = Join-Path $q1Dir "q1.stdout.log"
      $stderr = Join-Path $q1Dir "q1.stderr.log"
      $argsQ1 = Build-Q1Args -OutDir $q1Dir -D $expDraws -T $expTune -Ch $expChains -Co $expCores `
               -TA $expTA -MTD $expMTD -Rolling $expRolling -Cross $expCross -Extra $q1Extra
      Run-Python -Title ("Q1 SWEEP " + $name) -ArgList $argsQ1 -StdoutPath $stdout -StderrPath $stderr -MetaLogPath $MetaLog
    }
    else {
      throw "Experiment '$name' has invalid kind '$kind'. Use 'q4_only' or 'q1q4'."
    }

    # ---- run Q4 ----
    $stdout = Join-Path $q4Dir "q4.stdout.log"
    $stderr = Join-Path $q4Dir "q4.stderr.log"

    if ($Q4FlavorUsed -eq "v5") {
      # Backward compatibility: legacy {wj_source, wj_fixed} -> (wj_min,wj_max)
      if (($null -ne $expQ4) -and ($null -ne (Get-JsonProp $expQ4 "wj_source"))) {
        if ($wjs -eq "fixed") {
          $wjmin = $wjf
          $wjmax = $wjf
        } elseif ($wjs -eq "adaptive") {
          # keep current wjmin/wjmax (defaults or explicit)
        } elseif ($wjs -eq "q1_lambda") {
          throw "Experiment '$name': q4 v5 does not support wj_source='q1_lambda'. Use Q4Flavor=v2 (older q4 script) or set wj_min==wj_max as a fixed weight."
        }
      }

      $argsQ4 = Build-Q4ArgsV5 -Q1OutDir $q1UsedOut -OutDir $q4Dir -System $sys -WJMin0 $wjmin -WJMax0 $wjmax `
                -PopGamma0 $pg -DangerNorm0 $dn -MinObs $minob -WJFuseCap0 $wcap `
                -JudgeSaveTrigger0 $js_tr -JudgeSaveZdelta0 $js_zd -JudgeSaveGapThr0 $js_gt `
                -JudgeSaveJdiffThr0 $js_jt -JudgeSaveDelta0 $js_dl -TauJ0 $tauJ0 -Det $det -Extra $q4Extra
    } else {
      # If user provided only v5 style but using v2 flavor, try a narrow mapping
      if (($null -ne $expQ4) -and ($null -eq (Get-JsonProp $expQ4 "wj_source")) -and ($null -ne (Get-JsonProp $expQ4 "wj_min"))) {
        if ([math]::Abs($wjmin - $wjmax) -lt 1e-12) {
          $wjs = "fixed"; $wjf = $wjmin
        } else {
          throw "Experiment '$name': Q4Flavor=v2 cannot represent a wj range (wj_min != wj_max). Use Q4Flavor=v5 (recommended for your current q4 script)."
        }
      }

      $argsQ4 = Build-Q4ArgsV2 -Q1OutDir $q1UsedOut -OutDir $q4Dir -System $sys -WJSrc $wjs -WJFix $wjf `
                -MinObs $minob -Det $det -Extra $q4Extra
    }

    Run-Python -Title ("Q4 SWEEP " + $name) -ArgList $argsQ4 -StdoutPath $stdout -StderrPath $stderr -MetaLogPath $MetaLog

    $t1 = Get-Date
    $sec = [math]::Round(($t1 - $t0).TotalSeconds, 1)

    # Extract key metrics if summary exists
    $m = Read-Q4Summary -Q4OutDir $q4Dir
    $avg_deltaD = ""
    $avg_pred_judge_pct = ""
    $tech_strong_elim_rate_pred = ""
    $summary_path = ""
    if ($null -ne $m) {
      $summary_path = $m.path
      $o = $m.obj

      $v = Get-JsonProp $o "avg_deltaD"; if ($null -ne $v) { $avg_deltaD = $v }

      # v2: avg_pred_judge_pct ; v5: pred_judge_pct_mean
      $v = Get-JsonProp $o "avg_pred_judge_pct"; if ($null -ne $v) { $avg_pred_judge_pct = $v }
      $v = Get-JsonProp $o "pred_judge_pct_mean"; if (($null -ne $v) -and ([string]::IsNullOrWhiteSpace([string]$avg_pred_judge_pct))) { $avg_pred_judge_pct = $v }

      $v = Get-JsonProp $o "tech_strong_elim_rate_pred"; if ($null -ne $v) { $tech_strong_elim_rate_pred = $v }
    }

    $row = @{
      run_id = $RunId
      exp_name = $name
      kind = $kind
      q1_used = $q1UsedOut
      q4_out = $q4Dir
      draws = $expDraws
      tune = $expTune
      chains = $expChains
      cores = $expCores
      target_accept = $expTA
      max_treedepth = $expMTD
      rolling_eval = $expRolling
      cross_season = $expCross
      q4_system = $sys
      q4_min_obs_rate = $minob
      deterministic = $det
      runtime_sec = $sec
      q4_summary = $summary_path
      avg_deltaD = $avg_deltaD
      avg_pred_judge_pct = $avg_pred_judge_pct
      tech_strong_elim_rate_pred = $tech_strong_elim_rate_pred
      q4_flavor = $Q4FlavorUsed
      # keep some v5 params for traceability
      wj_min = $wjmin
      wj_max = $wjmax
      pop_gamma = $pg
      danger_norm = $dn
      wj_fuse_cap = $wcap
      judge_save_trigger = $js_tr
      judge_save_zdelta = $js_zd
    }

    Append-CSVRow -CsvPath $summaryCsv -Row $row
  }

  "Sweep done. Summary: $summaryCsv" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
}

"Pipeline finished: $RunId" | Out-File -FilePath $MetaLog -Encoding utf8 -Append
Write-Host "DONE. RunDir = $RunDir"
