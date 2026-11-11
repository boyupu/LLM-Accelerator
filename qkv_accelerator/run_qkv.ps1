param([string] $WslDistro)
& "$PSScriptRoot/../run_qkv.ps1" -WslDistro $WslDistro
exit $LASTEXITCODE
