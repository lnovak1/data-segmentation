<#
.SYNOPSIS
    Start the segstudy training server and show its status (spec section 9.2).

.DESCRIPTION
    Starts server/wsl/start.sh inside WSL2 (MLflow on port 5000 and the job worker), keeps the PC from
    sleeping while this window is open (SetThreadExecutionState; no power setting is changed), and shows
    the MLflow health and the newest jobs every 15 seconds. Stop with Ctrl+C or stop_server.bat; the
    running job checkpoints before the server exits. A log is kept in %LOCALAPPDATA%\segstudy\server.log.
#>
[Diagnostics.CodeAnalysis.SuppressMessageAttribute('PSAvoidUsingWriteHost', '', Justification = 'an interactive status window')]
[CmdletBinding()]
param(
    [string]$Distro = 'Ubuntu-24.04'
)
$ErrorActionPreference = 'Stop'

$logDir = Join-Path $env:LOCALAPPDATA 'segstudy'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir 'server.log'

function Write-ServerLog([string]$Message) {
    $line = '{0} {1}' -f (Get-Date).ToUniversalTime().ToString('u'), $Message
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

Add-Type -Namespace Segstudy -Name Power -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$esContinuous = [uint32]2147483648  # ES_CONTINUOUS
$esSystemRequired = [uint32]1        # ES_SYSTEM_REQUIRED
[void][Segstudy.Power]::SetThreadExecutionState($esContinuous -bor $esSystemRequired)

Write-ServerLog "starting the WSL side ($Distro)"
$wslArgs = @('-d', $Distro, '--', 'bash', '-lc', '~/segstudy/repo/server/wsl/start.sh')
$server = Start-Process -FilePath 'wsl.exe' -ArgumentList $wslArgs -WindowStyle Hidden -PassThru
try {
    while (-not $server.HasExited) {
        $health = 'down'
        try {
            $response = Invoke-WebRequest -Uri 'http://localhost:5000/health' -UseBasicParsing -TimeoutSec 5
            if ($response.StatusCode -eq 200) { $health = 'up' }
        } catch {
            $health = 'starting or down'
        }
        $statusCmd = 'cd ~/segstudy/repo && SEGSTUDY_TRACKING_URI=http://127.0.0.1:5000 uv run --no-sync segstudy status --limit 8 2>/dev/null'
        $jobs = & wsl.exe -d $Distro -- bash -lc $statusCmd
        Clear-Host
        Write-Host 'segstudy training server  (Ctrl+C or stop_server.bat to stop; the running job checkpoints first)'
        Write-Host ('MLflow: http://localhost:5000  [{0}]' -f $health)
        Write-Host ''
        foreach ($line in $jobs) { Write-Host $line }
        Start-Sleep -Seconds 15
    }
    Write-ServerLog 'the WSL side exited'
} finally {
    Write-ServerLog 'stopping'
    & (Join-Path $PSScriptRoot 'stop_server.bat')
    [void][Segstudy.Power]::SetThreadExecutionState($esContinuous)
}
