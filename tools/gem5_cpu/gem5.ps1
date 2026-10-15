param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Gem5Args
)

$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$repoLinux = (& wsl -e wslpath -a $repoRoot).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve project path in WSL' }
& wsl -e "$repoLinux/tools/gem5/build/X86/gem5.opt" @Gem5Args
exit $LASTEXITCODE
