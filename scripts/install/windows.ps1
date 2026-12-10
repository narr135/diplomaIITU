<#
.SYNOPSIS
Builds the project containers from Windows using WSL 2.

.DESCRIPTION
This is a small PowerShell wrapper around scripts/install/containers.sh.
It checks that WSL, Docker Engine and make are available inside WSL, then
runs the Linux installer there.

.PARAMETER Container
One or more containers: dev-cpu, prod-cpu, prod-cuda, or all.
ROCm containers are not available under WSL; use native Linux for those.

.PARAMETER All
Build every container supported under WSL.

.PARAMETER Start
Start exactly one selected container after building.

.PARAMETER Check
Check prerequisites and exit without building.

.PARAMETER InstallDeps
Install missing WSL dependencies first: make, git, curl and Docker Engine
via get-docker.sh. Run this from a normal PowerShell window: the script
uses sudo inside WSL and asks for the Linux/WSL password, not Windows UAC.
Administrator PowerShell is only needed for the initial wsl --install.

.PARAMETER Clone
Clone the repository inside WSL before installing. The default
destination is $HOME/diploma in the WSL home directory; an existing
clone is reused.

.PARAMETER RepoUrl
Git URL used with -Clone. Defaults to the upstream project repository.

.PARAMETER InstallDir
WSL destination for -Clone. Defaults to $HOME/diploma; use an absolute
path or a path starting with ~/.

.EXAMPLE
.\scripts\install\windows.ps1 -Container prod-cpu -Start

.EXAMPLE
.\scripts\install\windows.ps1 -All

.EXAMPLE
.\scripts\install\windows.ps1 -InstallDeps -Container prod-cpu -Start

.EXAMPLE
.\scripts\install\windows.ps1 -Clone -InstallDeps -Container prod-cpu -Start
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Container = @(),

    [switch]$All,
    [switch]$Start,
    [switch]$Check,
    [switch]$InstallDeps,
    [switch]$Clone,
    [string]$RepoUrl = "https://github.com/narr135/diplomaIITU.git",
    [string]$InstallDir = ""
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-Error "WSL is not installed. Run 'wsl --install -d Ubuntu-24.04' in an Administrator PowerShell, reboot, then retry. See docs/wsl.md."
}

$probeDefault = "true"
& wsl.exe -e bash -lc $probeDefault
if ($LASTEXITCODE -ne 0) {
    Write-Error "No usable WSL distribution is available. Run 'wsl --install -d Ubuntu-24.04' first. See docs/wsl.md."
}

if (-not $InstallDeps) {
    $probe = "command -v docker >/dev/null 2>&1 && command -v make >/dev/null 2>&1 && docker info >/dev/null 2>&1"
    if ($Clone) {
        $probe = "command -v git >/dev/null 2>&1 && " + $probe
    }
    & wsl.exe -e bash -lc $probe
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Docker Engine, make and/or git are not ready inside WSL." -ForegroundColor Yellow
        Write-Host "Inside your WSL Ubuntu terminal run:"
        Write-Host "  sudo apt update && sudo apt install -y make git"
        Write-Host "  curl -fsSL https://get.docker.com | sudo sh"
        Write-Host "  sudo usermod -aG docker `$USER"
        Write-Host "Then run 'wsl --shutdown' in PowerShell, reopen WSL, and retry."
        Write-Host "Or rerun this script with -InstallDeps."
        Write-Host "Full instructions: docs/wsl.md"
        exit 1
    }
}

if ($All -and $Container.Count -gt 0) {
    Write-Error "-All cannot be combined with -Container."
}

$arguments = @()
if ($All) { $arguments += "--all" }
if ($Start) { $arguments += "--start" }
if ($Check) { $arguments += "--check" }
if ($InstallDeps) { $arguments += "--install-deps" }
if ($Container.Count -gt 0) { $arguments += $Container }

$quoted = @()
foreach ($argument in $arguments) {
    if ($argument -match "\s") {
        $quoted += "'" + $argument.Replace("'", "'\''") + "'"
    } else {
        $quoted += $argument
    }
}
$argumentLine = $quoted -join " "

if ($Clone) {
    if (-not $RepoUrl) {
        Write-Error "-Clone requires -RepoUrl."
    }
    if ($InstallDeps) {
        $gitProbe = "if ! command -v git >/dev/null 2>&1; then sudo apt-get update && sudo apt-get install -y git; fi"
        & wsl.exe -e bash -lc $gitProbe
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Could not install git inside WSL. Install git and retry. See docs/wsl.md."
        }
    }
    if ($InstallDir) {
        $dirScript = "'" + $InstallDir.Replace("'", "'\''") + "'"
    } else {
        $dirScript = '"$HOME/diploma"'
    }
    $repoEscaped = $RepoUrl.Replace("'", "'\''")
    $cloneCommand = "dir=$dirScript; if [ -d `"`$dir/.git`" ]; then cd `"`$dir`"; else git clone '$repoEscaped' `"`$dir`" && cd `"`$dir`"; fi"
    $command = "$cloneCommand && DIPLOMA_INSTALL_PLATFORM=wsl bash scripts/install/linux.sh $argumentLine"
} else {
    $repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
    $wslPath = (& wsl.exe wslpath -a -u $repo).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $wslPath) {
        Write-Error "Could not convert the project path for WSL: $repo"
    }

    if ($wslPath -like "/mnt/*") {
        Write-Warning "The project is on a Windows drive ($wslPath). Builds and bind mounts are much faster from the WSL filesystem, for example ~/diploma."
    }

    $command = "cd '$($wslPath.Replace("'", "'\''"))' && DIPLOMA_INSTALL_PLATFORM=wsl bash scripts/install/linux.sh $argumentLine"
}

& wsl.exe -e bash -lc $command
exit $LASTEXITCODE
