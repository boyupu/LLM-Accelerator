param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $LauncherArgs
)

$linuxLauncher = (& wsl -e wslpath -a "$PSScriptRoot/run.py").Trim()
if ($LASTEXITCODE -ne 0) { throw '無法在 WSL 解析 run.py 路徑' }
& wsl -e python3 $linuxLauncher @LauncherArgs
exit $LASTEXITCODE
