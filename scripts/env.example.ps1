# Copy to scripts/env.ps1 and adjust cache paths if needed.
$env:HF_HOME = Join-Path $env:USERPROFILE '.cache\huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME 'datasets'
$env:HF_ASSETS_CACHE = Join-Path $env:HF_HOME 'assets'
$env:HF_XET_CACHE = Join-Path $env:HF_HOME 'xet'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
$env:HF_HUB_ETAG_TIMEOUT = '60'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
