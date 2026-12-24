param(
    [Parameter(Mandatory)][ValidateSet('lyg0318','lyg0383')][string]$Node,
    [ValidateRange(1024,65535)][int]$RemotePort = 18763,
    [ValidateRange(1024,65535)][int]$LocalPort = 18763
)
$ErrorActionPreference = 'Stop'
$sshPort = @{lyg0318=17800; lyg0383=24300}[$Node]
$key = 'C:/Users/Dennis/.ssh/id_ed25519_cluster_202612'
$known = 'C:/Users/Dennis/.ssh/autodemo-company-known-hosts'
$forward = "127.0.0.1:$($LocalPort):127.0.0.1:$RemotePort"
& ssh.exe -F none -i $key -o IdentitiesOnly=yes -o ForwardAgent=no -o BatchMode=yes `
    -o ConnectTimeout=15 -o StrictHostKeyChecking=yes -o GlobalKnownHostsFile=none `
    -o UpdateHostKeys=no -o "UserKnownHostsFile=$known" -o ExitOnForwardFailure=yes `
    -o ServerAliveInterval=30 -o ServerAliveCountMax=2 -N -T -L $forward -p $sshPort xkl@js3.blockelite.cn
exit $LASTEXITCODE
