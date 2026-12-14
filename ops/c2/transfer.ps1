# C2b only. Supply -Direction Upload|Download -DatasetDir D:\Logs\...\c2_latest
# -RunId <new approved run> -Endpoint <user@hostname> -Port <ssh port>
# -Node <expected compute hostname> -IdentityFile <key> -KnownHosts <pinned file>.
# Resolve host and trust paths per MONICA_READONLY_SETUP.md. No job submission.
param(
    [Parameter(Mandatory)][ValidateSet('Upload','Download')][string]$Direction,
    [Parameter(Mandatory)][string]$DatasetDir,
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunId,
    [Parameter(Mandatory)][ValidatePattern('^[a-z][a-z0-9_]*@[a-z0-9.-]+$')][string]$Endpoint,
    [Parameter(Mandatory)][ValidateRange(1,65535)][int]$Port,
    [Parameter(Mandatory)][ValidatePattern('^lyg[0-9]+$')][string]$Node,
    [Parameter(Mandatory)][string]$IdentityFile,
    [Parameter(Mandatory)][string]$KnownHosts
)
$ErrorActionPreference = 'Stop'
$repo = (Get-Item -LiteralPath "$PSScriptRoot\..\..").FullName
$python = 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe'
$root = (Get-Item -LiteralPath $DatasetDir).FullName
$remote = "/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/milestone_c/$RunId"
$options = @('-F','none','-i',(Get-Item -LiteralPath $IdentityFile).FullName,
    '-o','IdentitiesOnly=yes','-o','ForwardAgent=no','-o','BatchMode=yes',
    '-o','ConnectTimeout=15','-o','ConnectionAttempts=1','-o','ServerAliveInterval=15',
    '-o','ServerAliveCountMax=2','-o','StrictHostKeyChecking=yes','-o','GlobalKnownHostsFile=none',
    '-o','UpdateHostKeys=no','-o',('UserKnownHostsFile=' + (Get-Item -LiteralPath $KnownHosts).FullName))

function Invoke-C2Remote([string]$Command) {
    $reply = & ssh @options -p $Port $Endpoint $Command
    if ($LASTEXITCODE -ne 0) { throw 'Remote verification failed' }
    return $reply
}
function Copy-C2Files([string[]]$Sources, [string]$Target) {
    & scp @options -q -P $Port @Sources $Target
    if ($LASTEXITCODE -ne 0) { throw 'Transfer stopped. Reconcile partial files before proceeding.' }
}
function Get-C2Hash([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

# Recompute the closed file allowlist and hashes, including nested link checks.
Push-Location -LiteralPath $repo
try {
    $check = @'
import sys
from pathlib import Path
from perception import Budget, verify_public, regular, require, MIB
b = Budget(sys.argv[1])
require(len(verify_public(b.root/'public')) == 52, 'Expected the frozen batch')
for name in ['c2_worker.py','perception.py','perception_assets.py','hardware_contracts.py','ops/c2/job.sh']:
    regular(Path(name).absolute())
print(288*MIB - b.used['predictions'])
'@
    $remaining = $check | & $python -B - $root
    if ($LASTEXITCODE -ne 0) { throw 'Invalid local bundle' }
} finally { Pop-Location }
if ((Invoke-C2Remote 'hostname') -cne $Node) { throw 'Unexpected compute node' }

if ($Direction -eq 'Upload') {
    $mapping = @{}
    $manifest = Get-Content -LiteralPath "$root\public\transfer_manifest.json" -Raw | ConvertFrom-Json
    foreach ($entry in $manifest.PSObject.Properties) {
        $mapping["public/$($entry.Name)"] = "$root\public\$($entry.Name)"
    }
    $mapping['public/transfer_manifest.json'] = "$root\public\transfer_manifest.json"
    foreach ($name in 'c2_worker.py','perception.py','perception_assets.py','hardware_contracts.py') {
        $mapping[$name] = "$repo\$name"
    }
    $mapping['job.sh'] = "$PSScriptRoot\job.sh"
    $bytes = ($mapping.Values | ForEach-Object { (Get-Item -LiteralPath $_).Length } |
              Measure-Object -Sum).Sum
    if ($bytes -gt 368MB) { throw 'Upload exceeds input budget' }
    $parent = $remote.Substring(0, $remote.LastIndexOf('/'))
    $free = Invoke-C2Remote "set -e; test ! -e $remote; realpath -e $parent | grep -Fxq $parent; df -B1 --output=avail $parent | tail -1"
    if ([long]$free -lt 11GB) { throw 'Remote disk reserve' }
    Invoke-C2Remote "set -e; umask 077; mkdir $remote; cd $remote; mkdir -p public/frames public/packets public/assets/fork_v1 public/assets/cup_v1"
    foreach ($group in ($mapping.Keys | Group-Object { ([string][IO.Path]::GetDirectoryName($_)).Replace('\','/') })) {
        $sources = @($group.Group | ForEach-Object { $mapping[$_] })
        Copy-C2Files $sources "${Endpoint}:$remote/$($group.Name)/"
    }
    $lines = Invoke-C2Remote "cd $remote && sha256sum $($mapping.Keys -join ' ')"
    if ($lines.Count -ne $mapping.Count) { throw 'Incomplete upload' }
    foreach ($line in $lines) {
        $hash, $name = $line -split '\s+',2
        if (!$mapping.ContainsKey($name) -or $hash -cne (Get-C2Hash $mapping[$name])) { throw 'Upload mismatch' }
    }
} else {
    # Download to a new folder, preserving the host smoke evidence.
    $dest = "$root\predictions\gpu"
    if (Test-Path -LiteralPath $dest) { throw 'Use a fresh return directory' }
    $folder = "$remote/predictions"
    $lines = Invoke-C2Remote "set -e; cd $remote; grep -Fxq 0 application_exit; cd predictions; realpath . | grep -Fxq $folder; find . -mindepth 1 -maxdepth 1 -printf '%y %n %s %f\n'"
    $allowed = @('manifest.json','runtime.json')
    $tasks = (Get-Content -LiteralPath "$root\public\manifest.json" -Raw | ConvertFrom-Json).tasks
    foreach ($task in $tasks) {
        $stem = [IO.Path]::GetFileNameWithoutExtension($task)
        foreach ($tail in '.json','_mm.png','_robot_head_left.png','_robot_head_right.png') {
            $allowed += $stem + $tail
        }
    }
    $size = 0L
    $names = @()
    foreach ($line in $lines) {
        if ($line -cnotmatch '^f 1 ([0-9]+) ([a-z0-9_.]+)$') { throw 'Unexpected remote entry' }
        $size += [long]$Matches[1]
        $names += $Matches[2]
    }
    if (Compare-Object $allowed $names -CaseSensitive) { throw 'Unexpected prediction set' }
    if ($size -gt [long]$remaining -or (Get-PSDrive D).Free -lt (10GB + $size)) { throw 'Return budget' }
    New-Item -ItemType Directory -Path $dest | Out-Null
    $digest = (Invoke-C2Remote "cd $folder && sha256sum manifest.json") -split '\s+'
    Copy-C2Files @("${Endpoint}:$folder/manifest.json") $dest
    if ((Get-C2Hash "$dest\manifest.json") -cne $digest[0]) { throw 'Prediction manifest mismatch' }
    $files = Get-Content -LiteralPath "$dest\manifest.json" -Raw | ConvertFrom-Json
    $expected = @($allowed | Where-Object { $_ -ne 'manifest.json' })
    if (Compare-Object $expected $files.PSObject.Properties.Name -CaseSensitive) { throw 'Prediction manifest entries' }
    foreach ($name in $expected) {
        Copy-C2Files @("${Endpoint}:$folder/$name") $dest
        if ((Get-C2Hash "$dest\$name") -cne $files.$name) { throw 'Prediction mismatch' }
    }
}
