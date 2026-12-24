param(
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$InventoryDigest,
    [ValidateRange(1024,65535)][int]$Port = 18763
)
$ErrorActionPreference = 'Stop'
if ((Get-PSDrive -Name D).Free -lt 10GB) { throw 'D: reserve' }
if (-not $env:C3_VISION_TOKEN) { throw 'Missing process-local C3_VISION_TOKEN' }
$python = 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe'
& $python -B (Join-Path $PSScriptRoot '..\..\c3b_live_validate.py') --smoke --port $Port --inventory-digest $InventoryDigest
exit $LASTEXITCODE
