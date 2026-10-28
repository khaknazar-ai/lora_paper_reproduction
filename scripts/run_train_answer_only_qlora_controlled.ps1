$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$VenvName = '.venv-p2-qlora'
Set-Location $ProjectRoot
& (Join-Path $ProjectRoot "$VenvName\Scripts\Activate.ps1")
. (Join-Path $ProjectRoot 'scripts/env.ps1')
python -m src.training.train_qlora_sft --config configs/train_answer_only_qlora_controlled.yaml
