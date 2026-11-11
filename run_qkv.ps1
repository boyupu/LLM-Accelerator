param(
    [string] $WslDistro = 'Ubuntu-24.04',
    [ValidateSet('direct', 'legacy')] [string] $Transfer = 'direct',
    [switch] $CompareTransfers
)
$repoPath = $PSScriptRoot.Replace('\', '/')
$scriptPath = & wsl -d $WslDistro --exec wslpath -a "$repoPath/new_code/examples/transformer/qkv_experiment.py"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve QKV script path' }
$outputPath = & wsl -d $WslDistro --exec wslpath -a "$repoPath/.runs/qkv_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve output path' }
$qkvArguments = @('--output', $outputPath.Trim(), '--transfer', $Transfer)
if ($CompareTransfers) { $qkvArguments += '--compare-transfers' }
& wsl -d $WslDistro --exec python3 $scriptPath.Trim() @qkvArguments
exit $LASTEXITCODE
