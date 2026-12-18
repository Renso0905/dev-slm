# Use a fresh Python process so isolation and deterministic CUDA settings apply at startup.
$ErrorActionPreference = 'Stop'
$python = 'G:/dev-slm/.venv/Scripts/python.exe'
$runArgs = $args
if ($runArgs.Count -eq 0) { $runArgs = @('--status') }
$vars = @{
    PYTHONPATH = "$PSScriptRoot\tests\isolated5i;$PSScriptRoot"
    PYTHONUTF8 = '1'
    PYTHONDONTWRITEBYTECODE = '1'
    CUBLAS_WORKSPACE_CONFIG = ':4096:8'
    OMP_NUM_THREADS = '3'
    RAYON_NUM_THREADS = '2'
}
$before = @{}
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($key in $vars.Keys) {
        $before[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $vars[$key], 'Process')
    }
    & $python -B -u -m train_readout @runArgs
    if ($LASTEXITCODE -ne 0) { throw "Readout exited with code $LASTEXITCODE" }
} finally {
    foreach ($key in $before.Keys) {
        [Environment]::SetEnvironmentVariable($key, $before[$key], 'Process')
    }
    Pop-Location
}
