param(
    [ValidateSet('fp32', 'bf16')]
    [string] $Mode = 'fp32'
)

$linuxScript = (& wsl -e wslpath -a "$PSScriptRoot/run_transformer.sh").Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve gem5 runner path in WSL' }
& wsl -e bash $linuxScript $Mode
exit $LASTEXITCODE
