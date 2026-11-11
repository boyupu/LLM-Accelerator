param([string] $WslDistro)

$wslArgs = @()
if ($WslDistro) { $wslArgs = @('-d', $WslDistro) }
$scriptPath = & wsl @wslArgs -e wslpath -a "$PSScriptRoot/new_code/examples/transformer/qkv_experiment.py"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve QKV script path' }
$outputPath = & wsl @wslArgs -e wslpath -a "$PSScriptRoot/.runs/qkv_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve output path' }
& wsl @wslArgs -e python3 $scriptPath.Trim() --output $outputPath.Trim()
exit $LASTEXITCODE
