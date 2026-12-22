#Requires -Version 5.1
<#
心跳监视开关（桌面用）
----------------------
双击一次：启动监视器（后台隐藏，每 15 秒探活一次 http://127.0.0.1:8000）
再双击一次：停掉它

控制台输出保持 ASCII —— 这台机器上父进程和子进程同时写控制台会把中文重绘成
"重重叠叠"，所以人话写进 logs\heartbeat\monitor.log，窗口里只给状态行。
#>

param(
    [switch]$NoPause,
    [string]$Url = "http://127.0.0.1:8000",
    [int]$Interval = 15,
    [string]$Root = ""
)

$ErrorActionPreference = "Stop"

if (-not $Root) {
    $Root = Split-Path -Parent $PSScriptRoot
}
Set-Location $Root

$outDir = Join-Path $Root "logs\heartbeat"
if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir -Force | Out-Null }
$stdout = Join-Path $outDir "monitor.out.log"
$stderr = Join-Path $outDir "monitor.err.log"
$statePath = Join-Path $outDir "monitor.json"
$humanLog = Join-Path $outDir "monitor.log"

function Write-Human([string]$Text) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Text
    Add-Content -Path $humanLog -Value $line -Encoding UTF8
}

function Find-Python {
    $venv = Join-Path $Root ".venv\Scripts\python.exe"
    if (Test-Path $venv) { return $venv }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "没有找到 python（先创建 .venv 或安装 Python）"
}

function Find-Monitor {
    @(Get-CimInstance Win32_Process -Filter "Name like '%python%'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like "*heartbeat_server.py*" })
}

function Test-Service {
    try {
        $response = Invoke-WebRequest -Uri "$Url/health" -TimeoutSec 4 -UseBasicParsing
        return ($response.StatusCode -eq 200)
    } catch {
        return $false
    }
}

$running = @(Find-Monitor | Sort-Object ProcessId -Unique)
if ($running.Count -gt 0) {
    foreach ($proc in $running) {
        Write-Host ("[stop] monitor pid {0}" -f $proc.ProcessId)
        try {
            Stop-Process -Id $proc.ProcessId -Force -ErrorAction Stop
        } catch {
            Write-Host "       (already gone)"
        }
    }
    Remove-Item $statePath -ErrorAction SilentlyContinue
    Write-Human "监视器已停止（手动关闭，共 $($running.Count) 个进程）"
    Write-Host ""
    Write-Host "[OFF] Heartbeat monitor stopped."
    Write-Host "      Phone alerts are quiet until you start it again."
} else {
    $python = Find-Python
    $alive = Test-Service
    if (-not $alive) {
        Write-Host "[warn] $Url/health is not answering right now."
        Write-Host "       The monitor will still start and report DOWN immediately."
    }

    Write-Host "[start] launching heartbeat monitor ..."
    $proc = Start-Process -FilePath $python `
        -ArgumentList @("-u", "scripts\heartbeat_server.py", "--url", $Url, "--interval", "$Interval") `
        -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr

    Start-Sleep -Seconds 6
    if ($proc.HasExited) {
        Write-Host "[ERR] monitor exited immediately (code $($proc.ExitCode))."
        if (Test-Path $stderr) {
            Write-Host "--- last error lines ---"
            Get-Content $stderr -Tail 5 | ForEach-Object { Write-Host $_ }
        }
        Write-Human "监视器启动失败，退出码 $($proc.ExitCode)"
    } else {
        $state = [ordered]@{
            pid        = $proc.Id
            url        = $Url
            interval   = $Interval
            started_at = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
        }
        ($state | ConvertTo-Json) | Set-Content -Path $statePath -Encoding UTF8
        Write-Human "监视器已启动：pid $($proc.Id)，每 $Interval 秒探活 $Url/health"
        Write-Host ""
        Write-Host ("[ON ] Heartbeat monitor running (pid {0})." -f $proc.Id)
        Write-Host ("      Watching {0} every {1}s." -f $Url, $Interval)
        Write-Host "      Double-click this shortcut again to stop it."
        if (-not $alive) { Write-Host "      Status right now: DOWN (service is not answering)." }
    }
}

Write-Host ""
Write-Host "Logs: logs\heartbeat\monitor.log (plain text) / monitor.out.log (raw)"
if (-not $NoPause) {
    Write-Host "Press Enter to close this window..."
    $null = Read-Host
}
exit 0
