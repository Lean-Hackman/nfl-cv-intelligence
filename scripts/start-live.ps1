[CmdletBinding()]
param(
    [switch]$Demo,
    [switch]$Espn,
    [string]$GameId,
    [string]$EventsFile,
    [string]$EventsUrl,
    [int]$Monitor = 1,
    [string]$Region,
    [string]$Device = "0",
    [string]$Output
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not $Output) {
    $Output = "runs/session-$(Get-Date -Format 'yyyyMMdd-HHmmss').jsonl"
}
$liveArgs = @("-m", "nflcv.live.app", "--output", $Output)
if ($Demo) {
    if ($Espn -or $EventsFile -or $EventsUrl) { throw "Demo cannot mix with real event sources." }
    $liveArgs += "--demo"
} else {
    if (-not $GameId) { throw "Supply -GameId (discover with python -m nflcv.live.app --list-games)." }
    $liveArgs += @("--game-id", $GameId, "--monitor", "$Monitor", "--device", $Device)
    if ($Region) { $liveArgs += @("--region", $Region) } else { $liveArgs += "--select-region" }
    if ($Espn) { $liveArgs += "--espn" }
    if ($EventsFile) { $liveArgs += @("--events-file", $EventsFile) }
    if ($EventsUrl) { $liveArgs += @("--events-url", $EventsUrl) }
}
# Use the user's activated environment; never replace an existing CUDA install.
& python @liveArgs
exit $LASTEXITCODE
