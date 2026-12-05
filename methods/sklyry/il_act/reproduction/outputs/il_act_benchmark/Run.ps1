param(
  [ValidateSet('check','dev','report')][string]$Action='check',
  [Parameter(ValueFromRemainingArguments=$true)][string[]]$ExtraArgs
)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
& wsl.exe --distribution Ubuntu-22.04 --cd $taskRoot -- bash outputs/il_act_benchmark/run.sh $Action @ExtraArgs
exit $LASTEXITCODE
