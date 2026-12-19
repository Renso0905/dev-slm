# Start the local comparison Workbench independently of any trainer.
param(
    [string]$Workspace = (Join-Path (Split-Path -Parent $PSScriptRoot) 'dev-slm'),
    [string]$ReadoutRuns = (Join-Path (Split-Path -Parent $PSScriptRoot) 'dev-slm-readout/runs'),
    [int]$Port = 7864
)
$ErrorActionPreference = 'Stop'
$Workspace = (Resolve-Path -LiteralPath $Workspace).Path
$ReadoutRuns = (Resolve-Path -LiteralPath $ReadoutRuns).Path
$python = Join-Path $Workspace '.venv/Scripts/python.exe'
$logs = Join-Path $PSScriptRoot 'runs/playground'
$url = "http://127.0.0.1:$Port"
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    $active = (Invoke-RestMethod -Uri "$url/api/runs" -TimeoutSec 15).runs
    if ($active | Where-Object { $_.unified }) {
        Write-Output "Workbench is already running at $url"
        return
    }
    throw "Port $Port is already in use."
}
New-Item -Path $logs -ItemType Directory -Force | Out-Null
$envVars = @{
    PYTHONPATH = "$PSScriptRoot\tests\isolated5i;$PSScriptRoot"
    PYTHONUTF8 = '1'
    OMP_NUM_THREADS = '2'
    RAYON_NUM_THREADS = '2'
}
$old = @{}
try {
    foreach ($name in $envVars.Keys) {
        $old[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $envVars[$name], 'Process')
    }
    $server = Start-Process -FilePath $python -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru `
        -ArgumentList @('-B', '-u', '-m', 'readout_playground', '--port', "$Port",
            '--workspace', ('"' + $Workspace + '"'), '--readout-runs', ('"' + $ReadoutRuns + '"')) `
        -RedirectStandardOutput "$logs/$Port.log" -RedirectStandardError "$logs/$Port.err"
} finally {
    foreach ($name in $old.Keys) {
        [Environment]::SetEnvironmentVariable($name, $old[$name], 'Process')
    }
}
for ($i = 0; $i -lt 90; $i++) {
    if ($server.HasExited) { throw "Workbench failed to start. See $logs/$Port.err" }
    if (Select-String -LiteralPath "$logs/$Port.log" -Pattern 'Workbench at' -Quiet) {
        Write-Output "Workbench ready at $url"
        return
    }
    Start-Sleep -Seconds 1
}
throw "Workbench startup took longer than expected. See $logs/$Port.log"
