param([string] $WslDistro = 'Ubuntu-24.04')
$scriptPath = & wsl -d $WslDistro -- wslpath -a "$PSScriptRoot/new_code/examples/transformer/qkv_experiment.py"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve QKV script path' }
$outputPath = & wsl -d $WslDistro -- wslpath -a "$PSScriptRoot/.runs/qkv_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve output path' }
& wsl -d $WslDistro -- python3 $scriptPath.Trim() --output $outputPath.Trim()
exit $LASTEXITCODE
