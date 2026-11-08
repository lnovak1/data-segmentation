<#
.SYNOPSIS
    One-time setup of the segstudy training server on Windows (spec section 9.2; docs/setup_pc.md).

.DESCRIPTION
    Checks the NVIDIA driver, WSL 2, the Ubuntu distribution, the GPU inside WSL and that bootstrap.sh
    has finished. Then copies the launcher scripts to %LOCALAPPDATA%\segstudy\bin, registers the per-user
    Scheduled Task 'segstudy-server' (starts the server when you log on) and puts a 'segstudy server'
    shortcut on the desktop. It changes no power, network or security setting. Run it as your normal user.
#>
[Diagnostics.CodeAnalysis.SuppressMessageAttribute('PSAvoidUsingWriteHost', '', Justification = 'an interactive installer')]
[CmdletBinding()]
param(
    [string]$Distro = 'Ubuntu-24.04'
)
$ErrorActionPreference = 'Stop'
$script:missing = 0

function Test-Step([string]$Name, [scriptblock]$Check, [string]$Fix) {
    $ok = $false
    try { $ok = [bool](& $Check) } catch { $ok = $false }
    if ($ok) {
        Write-Host "[ok]  $Name"
    } else {
        Write-Host "[fix] $Name -> $Fix"
        $script:missing += 1
    }
}

Test-Step 'NVIDIA driver on Windows' {
    $null = & nvidia-smi.exe
    $LASTEXITCODE -eq 0
} 'install the latest NVIDIA driver (the RTX 5070 needs CUDA 12.8 or newer)'
Test-Step 'WSL installed' {
    $null = & wsl.exe --status
    $LASTEXITCODE -eq 0
} 'run in an administrator PowerShell: wsl --install'
Test-Step "$Distro installed in WSL" {
    $names = (& wsl.exe -l -q) -replace "`0", ''
    $names -contains $Distro
} "run: wsl --install -d $Distro"
Test-Step 'GPU visible inside WSL' {
    $null = & wsl.exe -d $Distro -- nvidia-smi
    $LASTEXITCODE -eq 0
} 'update the Windows NVIDIA driver (never install a driver inside WSL)'
Test-Step 'bootstrap.sh finished inside WSL' {
    & wsl.exe -d $Distro -- test -f ~/segstudy/.bootstrap-done
    $LASTEXITCODE -eq 0
} 'inside Ubuntu run: bash bootstrap.sh <repository URL> (docs/setup_pc.md, step 3)'

if ($script:missing -gt 0) {
    Write-Host ''
    Write-Host "$($script:missing) item(s) to fix; run this script again afterwards."
    exit 1
}

$bin = Join-Path $env:LOCALAPPDATA 'segstudy\bin'
New-Item -ItemType Directory -Force -Path $bin | Out-Null
foreach ($file in 'start_server.bat', 'start_server.ps1', 'stop_server.bat') {
    Copy-Item -Path (Join-Path $PSScriptRoot $file) -Destination $bin -Force
}
$startBat = Join-Path $bin 'start_server.bat'

$action = New-ScheduledTaskAction -Execute $startBat -WorkingDirectory $bin
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName 'segstudy-server' -Action $action -Trigger $trigger -Settings $settings `
    -Description 'Starts the segstudy training server (MLflow + job worker in WSL2) at logon.' -Force | Out-Null
Write-Host "[ok]  Scheduled Task 'segstudy-server' starts the server when $env:USERNAME logs on"

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'segstudy server.lnk'))
$shortcut.TargetPath = $startBat
$shortcut.WorkingDirectory = $bin
$shortcut.Save()
Write-Host '[ok]  desktop shortcut: segstudy server'
Write-Host ''
Write-Host 'Done. Double-click the shortcut to start the server now (it also starts at every logon).'
Write-Host 'Before long runs: set Windows Update active hours or pause updates (docs/setup_pc.md, step 6).'
