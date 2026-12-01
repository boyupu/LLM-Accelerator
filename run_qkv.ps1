param(
    [string] $WslDistro,
    [ValidateSet('direct', 'legacy')] [string] $Transfer = 'direct',
    [switch] $CompareTransfers
)
$repoPath = $PSScriptRoot.Replace('\', '/')
$wslArgs = @()
if ($WslDistro) { $wslArgs = @('-d', $WslDistro) }
$scriptPath = & wsl @wslArgs --exec wslpath -a "$repoPath/new_code/examples/transformer/qkv_experiment.py"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve QKV script path' }
$outputPath = & wsl @wslArgs --exec wslpath -a "$repoPath/.runs/qkv_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve output path' }
$qkvArguments = @('--output', $outputPath.Trim(), '--transfer', $Transfer)
if ($CompareTransfers) { $qkvArguments += '--compare-transfers' }
& wsl @wslArgs --exec python3 $scriptPath.Trim() @qkvArguments
exit $LASTEXITCODE
