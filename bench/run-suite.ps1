[CmdletBinding()]
param([ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Suffix='Local')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python=Join-Path (Get-Location) '.venv\Scripts\python.exe'
function Invoke-PrivateEvaluation {
    param([string]$Tag,[string]$Script,[string[]]$Options=@())
    & $python -B -X utf8 -u bench\isolated.py ($Tag+$Suffix) $Script @Options
    if ($LASTEXITCODE) { throw "Failed in $Tag. See logs\$Tag$Suffix.txt" }
}
& $python -B -X utf8 bench\selfcheck.py
if ($LASTEXITCODE) { throw 'Selfcheck failed' }
Invoke-PrivateEvaluation 'click' 'actual' @('10','--settle')
Invoke-PrivateEvaluation 'watch' 'continuous' @('5')
Invoke-PrivateEvaluation 'speech' 'voice_zh'
Invoke-PrivateEvaluation 'flow' 'live_run' @('--full')
Invoke-PrivateEvaluation 'retract' 'retract'
Invoke-PrivateEvaluation 'rolling' 'rollover' @('31')
Invoke-PrivateEvaluation 'ablation' 'practice_model'
Invoke-PrivateEvaluation 'ui' 'ui' @('--full')
Invoke-PrivateEvaluation 'entry' 'entry'
Write-Output "Finished. Raw observations use suffix $Suffix under results and logs."
