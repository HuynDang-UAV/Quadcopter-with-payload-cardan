<#
cpu_probe.ps1 - read-only CPU monitor to find which process slows Simulink down while a flight runs.

Run in a SEPARATE PowerShell window just before pressing Run in Simulink; stop with Ctrl+C (or it ends after -Minutes).
    powershell -ExecutionPolicy Bypass -File cpu_probe.ps1 -Minutes 6

Writes two files into -OutDir (default: cpu_probe_out next to this script):
    win_<stamp>.csv  : unix_utc_s, total_cpu_pct, then CPU% of one core for MATLAB, vmmemWSL, chrome, Code, msedge
                       (100 = one fully busy core; machine has 20 logical processors)
    wsl_<stamp>.txt  : every -IntervalSec a block "T <unix_utc_s>" followed by the top CPU consumers inside WSL
                       (gz sim server/gui, px4, python3 = tcn_node/bridge, MicroXRCEAgent, ...); %CPU is also of one core.
unix_utc_s is the same clock as the timestamps in the bridge log lines ("[1796637859.36...]"), so the rows can be
lined up with the 'Freq | ... torque_cmd' lines.
It only reads counters; it starts nothing besides one `top` loop inside WSL, which is stopped on exit.
#>
param(
    [double]$Minutes = 6,
    [int]$IntervalSec = 5,
    [string]$Distro = "Ubuntu-22.04",
    [string]$OutDir = (Join-Path $PSScriptRoot "cpu_probe_out")
)

New-Item -ItemType Directory -Force $OutDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$winCsv = Join-Path $OutDir "win_$stamp.csv"
$wslTxt = Join-Path $OutDir "wsl_$stamp.txt"
$names = @("MATLAB", "vmmemWSL", "chrome", "Code", "msedge")
$nproc = [Environment]::ProcessorCount

"unix_utc_s,total_cpu_pct," + (($names | ForEach-Object { "cpu_$_" }) -join ",") | Set-Content $winCsv -Encoding ascii

# one persistent top loop inside WSL (second frame of `top -n 2` = instantaneous %CPU); the loop lives in a small .sh file
$shWin = Join-Path $OutDir "wsl_loop_$stamp.sh"
$shText = @(
    'while true; do',
    '  echo "T $(date +%s.%N)"',
    '  top -b -n 2 -d 1 -w200 | awk ''/^top -/{n++} n==2'' | sed -n ''7,16p''',
    ('  sleep ' + [Math]::Max($IntervalSec - 1, 1)),
    'done'
) -join "`n"
[IO.File]::WriteAllText($shWin, $shText + "`n")
$shWsl = (& wsl.exe -d $Distro -- wslpath -a ($shWin -replace '\\', '/')).Trim()
$p = Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", $Distro, "--", "bash", $shWsl) -PassThru -WindowStyle Hidden -RedirectStandardOutput $wslTxt
function Get-Cpu([string]$name) {
    $s = 0.0
    foreach ($x in (Get-Process -Name $name -ErrorAction SilentlyContinue)) { $s += [double]$x.CPU }
    return $s
}

# top Windows processes by CPU (grouped by name) every interval -> win_top_<stamp>.csv
$winTop = Join-Path $OutDir "win_top_$stamp.csv"
"unix_utc_s,top_processes(name=cpu_pct_of_one_core)" | Set-Content $winTop -Encoding ascii
function Get-CpuByName {
    $h = @{}
    foreach ($x in (Get-Process -ErrorAction SilentlyContinue)) {
        if ($null -ne $x.CPU) { $h[$x.Name] = [double]$h[$x.Name] + [double]$x.CPU }
    }
    return $h
}
$topPrev = Get-CpuByName
$prev = @{}
foreach ($n in $names) { $prev[$n] = Get-Cpu $n }
$tPrev = Get-Date
$end = $tPrev.AddMinutes($Minutes)
Write-Host "cpu_probe running for $Minutes min (Ctrl+C to stop). Output: $OutDir"
try {
    while ((Get-Date) -lt $end) {
        Start-Sleep -Seconds $IntervalSec
        $now = Get-Date
        $dt = ($now - $tPrev).TotalSeconds
        $tot = (Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction SilentlyContinue).CounterSamples[0].CookedValue
        $row = @([Math]::Round(([DateTimeOffset]$now).ToUnixTimeMilliseconds() / 1000.0, 2), [Math]::Round($tot, 1))
        foreach ($n in $names) {
            $c = Get-Cpu $n
            $row += [Math]::Round(100.0 * ($c - $prev[$n]) / $dt, 1)
            $prev[$n] = $c
        }
        $topNow = Get-CpuByName
        $top = foreach ($k in $topNow.Keys) { [pscustomobject]@{ n = $k; c = 100.0 * ($topNow[$k] - [double]$topPrev[$k]) / $dt } }
        $topLine = ($top | Sort-Object c -Descending | Select-Object -First 8 | ForEach-Object { "{0}={1:N0}" -f $_.n, $_.c }) -join ","
        "$($row[0]),$topLine" | Add-Content $winTop -Encoding ascii
        $topPrev = $topNow
        $tPrev = $now
        ($row -join ",") | Add-Content $winCsv -Encoding ascii
    }
}
finally {
    if ($p -and -not $p.HasExited) {
        & wsl.exe -d $Distro -- pkill -f "top -b -n 2" 2>$null
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "cpu_probe done: $winCsv , $wslTxt"
}
