$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$VenvName = '.venv-p2-qlora'
Set-Location $ProjectRoot
& (Join-Path $ProjectRoot "$VenvName\Scripts\Activate.ps1")
. (Join-Path $ProjectRoot 'scripts/env.ps1')
python -m src.data.build_gsm8k_splits --config configs/gsm8k_splits.yaml
