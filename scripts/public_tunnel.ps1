#Requires -Version 5.1
<#
  一键公网演示：本地大模型 + 本地 RAG 服务 + Cloudflare 临时隧道
  ------------------------------------------------------------
  · 双击项目根目录的「一键公网.bat」启动
  · 依次拉起：llama-server（本机 Qwen3-4B）→ uvicorn（RAG 服务）→ cloudflared（临时隧道）
  · 窗口里会打印 https://xxx.trycloudflare.com 地址，自动复制到剪贴板并打开浏览器
  · 关闭这个窗口（或 Ctrl+C）= 三个进程一起退出，不留后台进程

  参数：
    -Port 8000             本地端口
    -LlamaPort 1234        本地模型端口
    -ModelPath ""          指定 .gguf；留空自动在 LM Studio 模型目录里找
    -SkipModel             不启动本地模型（此时回落到 settings.yaml 的默认 provider）
    -BindLan               本地服务绑定 ::（同时收 IPv4 与 IPv6），让同网段的手机直接访问
    -LanOnly               只做局域网/校园网直连，不建公网隧道（评委手机同网时最快）
    -StartupTimeoutSeconds 180   等待服务就绪的上限（秒）
    -NoBrowser             不自动打开浏览器
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [int]$LlamaPort = 1234,
    [string]$ModelPath = "",
    [switch]$SkipModel,
    [switch]$BindLan,
    [switch]$LanOnly,
    [int]$StartupTimeoutSeconds = 180,
    [switch]$NoHeartbeat,
    [switch]$NoNamed,
    [switch]$AllowServeo,
    # SakuraFrp（港澳/海外节点免备案）：用 -Frp 走它，不走 Cloudflare
    [switch]$Frp,
    [string]$FrpToken = "",
    [string]$FrpTunnels = "",
    [string]$FrpExe = "",
    [string]$FrpUrl = "",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

# 控制台编码交给 bat 里的 chcp（中文系统 936）；PS 5.1 下再改 OutputEncoding 会让中文每个字画两遍。

$LogDir       = Join-Path $ProjectRoot "logs"
$Script:StepLog = Join-Path $LogDir "launcher-steps.log"
$ServerOut    = Join-Path $LogDir "uvicorn-tunnel.out.log"
$ServerErr    = Join-Path $LogDir "uvicorn-tunnel.err.log"
$TunnelOut    = Join-Path $LogDir "cloudflared.out.log"
$TunnelErr    = Join-Path $LogDir "cloudflared.err.log"
$LlamaOut     = Join-Path $LogDir "llama-server.log"
$LlamaErr     = Join-Path $LogDir "llama-server.err.log"
$HeartbeatOut = Join-Path $LogDir "heartbeat.out.log"
$HeartbeatErr = Join-Path $LogDir "heartbeat.err.log"
$FrpOut       = Join-Path $LogDir "frpc.out.log"
$FrpErr       = Join-Path $LogDir "frpc.err.log"
$UrlFile      = Join-Path $LogDir "tunnel-url.txt"
$PidFile      = Join-Path $LogDir "tunnel.pid.json"
$VenvPython   = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$LlamaBackends = Join-Path $env:USERPROFILE ".lmstudio\extensions\backends"
$LlamaModels   = Join-Path $env:USERPROFILE ".lmstudio\models"
$ModelId       = "qwen3-4b-instruct-2507"

# 模型已经下载好了，就别每次启动再去 huggingface 探测版本：
# hf-mirror 经常 429/500，会白等 30–60 秒并往日志里刷一堆无关告警。
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# 控制台只输出 ASCII（中文在某些 PS 5.1 控制台会被重复绘制）；
# 中文原文写进 logs\launcher-steps.log，出问题可以回看。
function Write-Log([string]$Text, [string]$Prefix = "") {
    if (-not $Script:StepLog) { return }
    $stamp = Get-Date -Format "HH:mm:ss"
    Add-Content -Path $Script:StepLog -Value ("[{0}] {1}{2}" -f $stamp, $Prefix, $Text) -Encoding UTF8
}

function Get-ConsoleText([string]$Text, [string]$Ascii) {
    # 这台机器的控制台在子进程同时写屏时会把中文重影（每个字画两遍），
    # 所以启动阶段的消息只打 ASCII；中文原文照样写进 logs\launcher-steps.log。
    # 想看中文提示可以设 RAG_CONSOLE_CN=1（重启窗口生效）。
    if ($Ascii -and $env:RAG_CONSOLE_CN -ne "1") { return $Ascii }
    return $Text
}

function Write-Step([string]$Text, [string]$Console = "") {
    Write-Log $Text
    $shown = Get-ConsoleText $Text $Console
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $shown) -ForegroundColor Cyan
}

function Write-Note([string]$Text, [string]$Console = "") {
    Write-Log $Text "! "
    $shown = Get-ConsoleText $Text $Console
    Write-Host ("  ! {0}" -f $shown) -ForegroundColor Yellow
}

function Find-Cloudflared {
    $candidates = @(
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "C:\Program Files\cloudflared\cloudflared.exe",
        (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\cloudflared.exe")
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Find-Frpc([string]$Explicit) {
    # frpc 不在 PATH 里也能用：优先 tools\（仓库自带），其次 scripts\，最后才看 PATH
    $candidates = @()
    if ($Explicit) { $candidates += $Explicit }
    $candidates += @(
        (Join-Path $ProjectRoot "tools\frpc.exe"),
        (Join-Path $ProjectRoot "tools\frpc_windows_amd64.exe"),
        (Join-Path $ProjectRoot "scripts\frpc.exe"),
        (Join-Path $ProjectRoot "scripts\frpc_windows_amd64.exe")
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { return (Resolve-Path $c).Path }
    }
    $cmd = Get-Command frpc -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Read-FrpConfig {
    # config\frp.yaml 只认三行：token / tunnels / url（都是可选的，命令行参数优先）
    $cfg = @{ token = ""; tunnels = ""; url = "" }
    $path = Join-Path $ProjectRoot "config\frp.yaml"
    if (-not (Test-Path $path)) { return $cfg }
    foreach ($line in (Get-Content $path -Encoding UTF8)) {
        if ($line -match "^\s*#" -or $line -notmatch ":") { continue }
        $parts = $line -split ":", 2
        $key = $parts[0].Trim()
        $val = $parts[1].Trim().Trim('"').Trim("'")
        switch ($key) {
            "token"   { $cfg.token = $val }
            "tunnels" { $cfg.tunnels = $val }
            "tunnel"  { $cfg.tunnels = $val }
            "url"     { $cfg.url = $val }
        }
    }
    return $cfg
}

function Get-FrpUrl([string[]]$Files) {
    # frpc 启动成功后会打印「连接方式 / 访问地址」，把其中的 http(s) 地址抓出来；
    # 顺手排掉 Sakura 自己的控制面域名（www.natfrp.com / api.natfrp.com / nya.globalslb.net）。
    $skip = @("www.natfrp.com", "api.natfrp.com", "nya.globalslb.net", "doc.natfrp.com", "natfrp.com/user")
    foreach ($f in $Files) {
        if (-not (Test-Path $f)) { continue }
        # frpc 写的是 UTF-8；用默认编码读会把中文读成乱码（地址是 ASCII 不影响，但日志行会进提示里）
        try { $text = Get-Content $f -Raw -Encoding UTF8 -ErrorAction Stop } catch { continue }
        if (-not $text) { continue }
        $matches2 = [regex]::Matches($text, "https?://[A-Za-z0-9._\-]+(?::\d+)?")
        for ($i = $matches2.Count - 1; $i -ge 0; $i--) {
            $cand = $matches2[$i].Value.TrimEnd("/")
            $hostPart = ($cand -split "://")[1].Split(":")[0].ToLower()
            if ($skip -contains $hostPart) { continue }
            return $cand
        }
        # Sakura 版 frpc 打印的是「>>frp-air.com:42551<<」，没有 http:// 前缀，端口就是对外端口；
        # 它同时会给一行「或使用节点 IP 连接 >>151.245.106.106:42551<<」，域名优先、IP 只作兜底。
        $bare = [regex]::Matches($text, ">>(?<hp>[A-Za-z0-9.\-]+:\d+)<<")
        $ipFallback = $null
        foreach ($m in $bare) {
            $hp = $m.Groups["hp"].Value
            $h = ($hp.Split(":"))[0]
            if ($skip -contains $h.ToLower()) { continue }
            if ($h -match '^\d+\.\d+\.\d+\.\d+$') {
                if (-not $ipFallback) { $ipFallback = "http://$hp" }
                continue
            }
            return "http://$hp"
        }
        if ($ipFallback) { return $ipFallback }
    }
    return $null
}

function Find-LlamaServer {
    if (-not (Test-Path $LlamaBackends)) { return $null }
    $dirs = Get-ChildItem $LlamaBackends -Directory -Filter "llama.cpp-*" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch "(?i)vulkan" -and (Test-Path (Join-Path $_.FullName "llama-server.exe")) }
    $ranked = $dirs | ForEach-Object {
        # CUDA 版优先，其次 AVX2；同类里挑版本号最高的
        $cuda = if ($_.Name -match "(?i)cuda12") { 0 } elseif ($_.Name -match "(?i)cuda") { 1 } else { 2 }
        $m = [regex]::Match($_.Name, "(\d+(?:\.\d+)+)$")
        $ver = if ($m.Success) { [version]$m.Groups[1].Value } else { [version]"0.0" }
        [pscustomobject]@{
            Name    = $_.Name
            Dir     = $_.FullName
            Exe     = (Join-Path $_.FullName "llama-server.exe")
            Cuda    = $cuda
            Version = $ver
        }
    } | Sort-Object Cuda, @{ Expression = "Version"; Descending = $true }
    if (-not $ranked) { return $null }
    return @{ Exe = $ranked[0].Exe; Dir = $ranked[0].Dir; Name = $ranked[0].Name }
}

function Find-CudaRuntime([string]$BackendName, [string]$BackendDir) {
    $vendorRoot = Join-Path (Split-Path -Parent $BackendDir) "vendor"
    if (-not (Test-Path $vendorRoot)) { return $null }
    # cuda12 后端必须配 cuda12 运行时，否则会以 0xC0000135 静默退出
    $pattern = if ($BackendName -match "(?i)cuda12") { "(?i)cuda12" } else { "(?i)cuda" }
    $dirs = Get-ChildItem $vendorRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $pattern } |
        Where-Object { Get-ChildItem $_.FullName -Filter "cudart64*.dll" -ErrorAction SilentlyContinue }
    if ($dirs) { return ($dirs | Select-Object -First 1).FullName }
    return $null
}

function Find-Gguf([string]$Explicit) {
    if ($Explicit) {
        if (Test-Path $Explicit) { return (Resolve-Path -LiteralPath $Explicit).Path }
        throw "指定的模型文件不存在：$Explicit"
    }
    if (-not (Test-Path $LlamaModels)) { return $null }
    $candidates = Get-ChildItem $LlamaModels -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch "(?i)(mmproj|embed)" }
    if (-not $candidates) { return $null }
    $preferred = $candidates | Where-Object { $_.Name -match "(?i)qwen3-4b-instruct-2507" } |
        Sort-Object Length -Descending | Select-Object -First 1
    if ($preferred) { return $preferred.FullName }
    return ($candidates | Sort-Object Length -Descending | Select-Object -First 1).FullName
}

function Test-LocalHealth([int]$TimeoutSec = 3) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec $TimeoutSec
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Test-LlamaHealth([int]$TimeoutSec = 3) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$LlamaPort/v1/models" -UseBasicParsing -TimeoutSec $TimeoutSec
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Stop-Tree($ProcId) {
    if (-not $ProcId) { return }
    if (Get-Process -Id $ProcId -ErrorAction SilentlyContinue) {
        try { & taskkill.exe /PID $ProcId /T /F 2>$null | Out-Null } catch { }
    }
}

# ---------- 前置检查 ----------
if (-not (Test-Path $VenvPython)) {
    throw "找不到虚拟环境：$VenvPython`n请先在项目目录执行一次环境安装。"
}

$cloudflared = Find-Cloudflared
if (-not $cloudflared) {
    throw "找不到 cloudflared（Cloudflare 隧道客户端）。`n安装命令：winget install --id Cloudflare.cloudflared -e"
}

# ---------- 固定域名（named tunnel）优先 ----------
# config\named_tunnel.json 写好 {"tunnel":"名字","hostname":"rag.域名"} 后，
# 启动器会先走 named tunnel（地址固定、不受 quick tunnel 的 429 限流影响）。
$NamedConf = Join-Path $ProjectRoot "config\named_tunnel.json"
$NamedTunnel = ""
$NamedHost = ""
$NamedUrl = ""
if (-not $NoNamed -and (Test-Path $NamedConf)) {
    try {
        $nc = Get-Content $NamedConf -Raw -Encoding UTF8 | ConvertFrom-Json
        $NamedTunnel = ([string]$nc.tunnel).Trim()
        $NamedHost = ([string]$nc.hostname).Trim().TrimEnd("/")
        if ($NamedTunnel -and $NamedHost) {
            $NamedUrl = "https://" + $NamedHost
        } else {
            $NamedTunnel = ""; $NamedHost = ""
        }
    } catch {
        $NamedTunnel = ""; $NamedHost = ""
    }
}

# ---------- 已经在跑就直接告诉他 ----------
# -LanOnly 不建隧道，跟上面那条通道无关，直接往下走。
if (-not $LanOnly -and (Test-Path $PidFile) -and (Test-Path $UrlFile)) {
    try {
        $prev = Get-Content $PidFile -Raw | ConvertFrom-Json
        if (Get-Process -Id $prev.tunnel_pid -ErrorAction SilentlyContinue) {
            $prevUrl = (Get-Content $UrlFile -Raw).Trim()
            Write-Host ""
            Write-Host "  已经有一条演示通道在运行（不是这个窗口起的）：" -ForegroundColor Yellow
            Write-Host "  $prevUrl" -ForegroundColor Green
            Write-Host "  这个地址可以直接用；要重开一条，请先关掉那个窗口（或用任务管理器结束 cloudflared）。" -ForegroundColor Yellow
            Write-Host ""
            if (-not $NoBrowser) { try { Start-Process $prevUrl } catch { } }
            # 别静默退出：双击 .bat 时窗口一闪而过，用户会以为"按钮坏了"
            Write-Host "  按回车关闭这个窗口..." -ForegroundColor DarkGray
            $null = Read-Host
            exit 0
        }
    } catch { }
}
if (-not $LanOnly) { Remove-Item $PidFile, $UrlFile -ErrorAction SilentlyContinue }

$server = $null
$tunnel = $null
$model = $null
$sshTunnel = $null
$tunnelKind = "cloudflare"
$reusedServer = $false
$reusedModel = $false

try {
    # ---------- 0. 本地大模型 ----------
    if ($SkipModel) {
        Write-Step "按要求跳过本地模型，使用 settings.yaml 里的默认 provider" "Skipping local model; using the provider from settings.yaml"
    } elseif (Test-LlamaHealth) {
        $reusedModel = $true
        $env:RAG_LLM__PROVIDER = "lmstudio"
        $env:RAG_LLM__MODEL = $ModelId
        $env:RAG_LLM__BASE_URL = "http://127.0.0.1:$LlamaPort/v1"
        # bge-m3 留在 CPU（够快、省显存），重排器走 GPU；启动时后台预热，第一问不再等模型加载
        $env:RAG_EMBEDDING__DEVICE = "cpu"
        $env:RAG_WARMUP = "1"
        Write-Step "本地模型服务已在 127.0.0.1:$LlamaPort 运行，直接复用" "Local model already running on 127.0.0.1:$LlamaPort - reusing"
    } else {
        $llama = Find-LlamaServer
        if (-not $llama) {
            throw "找不到 llama-server.exe。`n请先安装 LM Studio 并下载一个模型，或用 -ModelPath 指定 .gguf。"
        }
        $gguf = Find-Gguf $ModelPath
        if (-not $gguf) {
            throw "找不到本地模型文件（.gguf）。`n请在 LM Studio 里下载模型，或用 -ModelPath 指定路径。"
        }
        $vendor = Find-CudaRuntime $llama.Name $llama.Dir
        if ($vendor) { $env:PATH = "$vendor;$($llama.Dir);$env:PATH" }
        else { $env:PATH = "$($llama.Dir);$env:PATH" }

        Write-Step ("启动本地模型（{0}，首次加载约 10-20 秒）..." -f (Split-Path -Leaf $gguf)) ("Starting local model ({0}, first load ~10-20s)..." -f (Split-Path -Leaf $gguf))
        Remove-Item $LlamaOut, $LlamaErr -ErrorAction SilentlyContinue
        $model = Start-Process -FilePath $llama.Exe -ArgumentList @(
            "-m", "`"$gguf`"",
            "--host", "127.0.0.1", "--port", "$LlamaPort",
                # --parallel 2：两个人同时问不用排队。llama.cpp 把 -c 的总量平均分给
                # 每个 slot，所以这里保持 4096（每路 2048，够一次问答用），不要为了
                # 并发把 -c 也放大——8GB 显存放不下更大的 KV。
                "-c", "4096", "--parallel", "2",
                "-fa", "on", "-ngl", "99", "--jinja", "--threads", "8"
        ) -WorkingDirectory $llama.Dir -NoNewWindow `
          -RedirectStandardOutput $LlamaOut -RedirectStandardError $LlamaErr -PassThru

        $deadline = (Get-Date).AddSeconds(120)
        while ((Get-Date) -lt $deadline) {
            if (Test-LlamaHealth) { break }
            if ($model.HasExited) {
                $null = $model.WaitForExit(3000)
                $code = if ($null -ne $model.ExitCode) { $model.ExitCode } else { "未知" }
                throw "本地模型启动失败（exit $code），详见：$LlamaErr"
            }
            Start-Sleep -Milliseconds 700
        }
        if (-not (Test-LlamaHealth)) {
            throw "本地模型 120 秒内没有就绪，详见：$LlamaErr"
        }
        $env:RAG_LLM__PROVIDER = "lmstudio"
        $env:RAG_LLM__MODEL = $ModelId
        $env:RAG_LLM__BASE_URL = "http://127.0.0.1:$LlamaPort/v1"
        $env:RAG_EMBEDDING__DEVICE = "cpu"
        $env:RAG_WARMUP = "1"
        Write-Step "本地模型就绪：http://127.0.0.1:$LlamaPort/v1" "Model ready: http://127.0.0.1:$LlamaPort/v1"
    }

    # ---------- 1. 本地服务 ----------
    if (Test-LocalHealth) {
        $reusedServer = $true
        Write-Step "本地服务已在 127.0.0.1:$Port 运行，直接复用（关闭本窗口只会关掉隧道）" "RAG service already running on 127.0.0.1:$Port - reusing (closing this window stops only the tunnel)"
    } else {
        # 端口上已经有进程在监听、但 /health 不通：多半是上一个启动器留下的旧 uvicorn。
        # Windows 允许两个进程监听同一端口，请求会随机落到旧进程 —— 表现为"答案有时变了、
        # 有时特别卡"。宁可直接报错，也不要让两个实例同时对外服务。
        $stale = @()
        try {
            $stale = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop |
                Select-Object -ExpandProperty OwningProcess -Unique)
        } catch { $stale = @() }
        if ($stale.Count -gt 0) {
            $names = ($stale | ForEach-Object {
                $proc = Get-Process -Id $_ -ErrorAction SilentlyContinue
                if ($proc) { "$($proc.ProcessName)#$($_)" } else { "#$_" }
            }) -join ", "
            throw "端口 $Port 已被占用（$names），但它没有响应 /health —— 很可能是上一个启动器没退干净。`n请先 taskkill /PID <pid> /T /F 结束它，再重新双击启动器。"
        }
        Write-Step "启动本地服务..." "Starting RAG service..."
        Write-Note "首次加载 bge-m3 模型需要 1-2 分钟" "First bge-m3 load takes 1-2 min"
        # 只绑 127.0.0.1：外网流量全走 cloudflared，本机不必再对整个局域网开 8000。
        # 需要手机同 Wi-Fi 一起用就加 -BindLan（绑 :: 同时收 IPv4/IPv6，校园网 IPv6 直连最稳）。
        $bind = if ($BindLan -or $LanOnly) { "::" } else { "127.0.0.1" }
        # 让 /health 的 lan_urls 反映真实绑定：绑回环就别报告"局域网可访问"。
        $env:RAG_SERVER__HOST = $bind
        # 隧道跑在本机，所以 cloudflared 是唯一的"代理"：只信任 127.0.0.1 传来的
        # X-Forwarded-For（真实访客 IP）与 X-Forwarded-Proto（https）。
        # 公网入口默认收紧限流，避免拿到链接的人刷 LLM 额度。
        if (-not $env:RAG_SERVER__RATE_LIMIT_PER_MIN) { $env:RAG_SERVER__RATE_LIMIT_PER_MIN = "30" }
        if ($BindLan -or $LanOnly) {
            # Windows 上 uvicorn --host :: 是纯 IPv6（IPV6_V6ONLY 默认 1），想让 IPv4/IPv6
            # 都能连必须自己建双栈 socket，所以这里走 scripts\serve.py。
            $serverArgs = @((Join-Path $ProjectRoot "scripts\serve.py"),
                "--host", "::", "--port", "$Port",
                "--timeout-keep-alive", "120",
                "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1")
        } else {
            $serverArgs = @("-m", "uvicorn", "rag_assistant.api.main:app",
                "--host", $bind, "--port", "$Port", "--workers", "1",
                "--timeout-keep-alive", "120",
                "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1")
        }
        $server = Start-Process -FilePath $VenvPython -ArgumentList $serverArgs `
            -WorkingDirectory $ProjectRoot -NoNewWindow `
            -RedirectStandardOutput $ServerOut -RedirectStandardError $ServerErr -PassThru

        $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
        while ((Get-Date) -lt $deadline) {
            if (Test-LocalHealth) { break }
            if ($server.HasExited) {
                throw "本地服务启动失败（exit $($server.ExitCode)），详见：$ServerErr"
            }
            Start-Sleep -Milliseconds 700
        }
        if (-not (Test-LocalHealth)) {
            throw "本地服务在 $StartupTimeoutSeconds 秒内没有就绪，详见：$ServerErr"
        }
    }
    Write-Step "本地服务就绪：http://127.0.0.1:$Port/" "Service ready: http://127.0.0.1:$Port/"

    # ---------- 1.2 只走局域网/校园网：不建隧道，直接把地址打出来 ----------
    if ($LanOnly) {
        $lanUrls = @()
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5
            $lanUrls = @($health.lan_urls)
        } catch {
            $lanUrls = @("http://127.0.0.1:$Port/")
        }
        $lanFile = Join-Path $LogDir "lan-urls.txt"
        ($lanUrls -join "`r`n") | Set-Content -Path $lanFile -Encoding UTF8
        Write-Host ""
        Write-Host "  手机/评委设备与本机同一个网络时，直接打开下面任意一条：" -ForegroundColor Green
        foreach ($u in $lanUrls) { Write-Host "    $u" -ForegroundColor Cyan }
        Write-Host "  （IPv6 那条通常最快：不过 NAT、不过公网隧道；不支持 IPv6 就用 IPv4 那条）"
        Write-Host "  地址也写进了 logs\lan-urls.txt"
        Write-Host ""
        if (-not $NoBrowser -and $lanUrls.Count -gt 0) { Start-Process $lanUrls[0] }
        Write-Host "  按回车结束（会一并关掉本地服务）..." -ForegroundColor DarkGray
        $null = Read-Host
        return
    }

    # ---------- 1.5 心跳屏（ESP32-C3 的小屏，走蓝牙） ----------
    if (-not $NoHeartbeat) {
        Write-Step "启动心跳屏监视（蓝牙推送到 RAG-HB）..." "Starting heartbeat monitor (BLE -> RAG-HB)..."
        Remove-Item $HeartbeatOut, $HeartbeatErr -ErrorAction SilentlyContinue
        $heartbeat = Start-Process -FilePath $VenvPython `
            -ArgumentList @("-u", (Join-Path $ProjectRoot "scripts\heartbeat_server.py"), "--url", "http://127.0.0.1:$Port", "--interval", "5") `
            -WorkingDirectory $ProjectRoot -NoNewWindow `
            -RedirectStandardOutput $HeartbeatOut -RedirectStandardError $HeartbeatErr -PassThru
        Start-Sleep -Seconds 3
        if ($heartbeat.HasExited) {
            Write-Note "心跳屏监视启动失败（exit $($heartbeat.ExitCode)），详见：$HeartbeatErr" "Heartbeat monitor exited early; see $HeartbeatErr"
            $heartbeat = $null
        } else {
            Write-Step "心跳屏已推送（板子没插也不影响问答，日志：logs\heartbeat.out.log）" "Heartbeat running (log: logs\heartbeat.out.log)"
        }
    }

    # ---------- 2. 公网隧道（带 DNS 验证，没生效就换一条重试）----------
    if (-not $Frp) { Write-Step "创建 Cloudflare 临时隧道..." "Creating Cloudflare quick tunnel..." }
    $urlPattern = 'https://(?<host>[A-Za-z0-9-]+)\.trycloudflare\.com'
    # cloudflared 出错时会打印 api.trycloudflare.com 这类控制面域名，别把它当隧道地址
    $notTunnel = @("api", "www", "developers", "dash")
    $probeCode = @"
import socket, sys, time
try:
    import httpx
except Exception as exc:
    print('ERR no-httpx ' + type(exc).__name__)
    raise SystemExit(0)
from urllib.parse import urlsplit
url = sys.argv[1]
# 注意：host 可能带端口（Sakura 的地址形如 http://frp-air.com:42551），必须拆开，
# 否则 getaddrinfo('frp-air.com:42551', 443) 直接报 OSError，会白等 50 秒再误判失败。
parts = urlsplit(url)
host = parts.hostname
port = parts.port or (443 if parts.scheme == 'https' else 80)
for _ in range(10):
    try:
        socket.getaddrinfo(host, port)
        break
    except OSError:
        time.sleep(5)
else:
    print('ERR dns')
    raise SystemExit(0)
last = 'timeout'
for _ in range(6):
    try:
        print(httpx.get(url + '/health', timeout=15.0).status_code)
        break
    except Exception as exc:
        last = type(exc).__name__
        time.sleep(3)
else:
    print('ERR ' + last)
"@
    $url = $null
    $lastError = ""
    $probeError = ""
    $tunnel = $null
    $frpProc = $null
    $namedProc = $null

    # ---------- 2F. SakuraFrp（-Frp：港澳/海外节点免备案，延迟通常只有 Cloudflare 的 1/3）----------
    # 需要三样东西：frpc.exe（放 tools\ 或 -FrpExe 指定）、访问密钥、隧道 ID。
    # 密钥优先取 -FrpToken，其次环境变量 NATFRP_TOKEN，最后 config\frp.yaml 的 token；
    # 密钥只进命令行参数，不写日志、不打印。
    if ($Frp) {
        $frpcExe = Find-Frpc $FrpExe
        $frpCfg = Read-FrpConfig
        $frpTokenVal = if ($FrpToken) { $FrpToken } elseif ($env:NATFRP_TOKEN) { $env:NATFRP_TOKEN } else { $frpCfg.token }
        $frpIds = if ($FrpTunnels) { $FrpTunnels } elseif ($env:NATFRP_TARGET) { $env:NATFRP_TARGET } else { $frpCfg.tunnels }
        $frpExpected = if ($FrpUrl) { $FrpUrl } elseif ($frpCfg.url) { $frpCfg.url } else { "" }
        if (-not $frpcExe) {
            Write-Note "没找到 frpc.exe：放到 tools\frpc.exe，或加 -FrpExe <路径>；这次改走 Cloudflare" "frpc.exe not found (put it in tools\frpc.exe or pass -FrpExe); using Cloudflare"
        } elseif (-not $frpTokenVal -or -not $frpIds) {
            Write-Note "缺 Sakura 访问密钥或隧道 ID：填 config\frp.yaml 的 token / tunnels；这次改走 Cloudflare" "Missing Sakura token or tunnel id (config\frp.yaml); using Cloudflare"
        } else {
            Write-Step "启动 SakuraFrp 隧道（隧道 $frpIds）..." "Starting the SakuraFrp tunnel ($frpIds)..."
            Remove-Item $FrpOut, $FrpErr -ErrorAction SilentlyContinue
            $frpProc = Start-Process -FilePath $frpcExe `
                -ArgumentList @("-f", ("{0}:{1}" -f $frpTokenVal, $frpIds)) `
                -WorkingDirectory $ProjectRoot -NoNewWindow `
                -RedirectStandardOutput $FrpOut -RedirectStandardError $FrpErr -PassThru
            $deadline = (Get-Date).AddSeconds(60)
            $frpUrlFound = $null
            while ((Get-Date) -lt $deadline) {
                Start-Sleep -Milliseconds 500
                $frpUrlFound = Get-FrpUrl @($FrpOut, $FrpErr)
                if ($frpUrlFound) { break }
                if ($frpProc.HasExited) { break }
            }
            if (-not $frpUrlFound -and $frpExpected) { $frpUrlFound = $frpExpected.TrimEnd("/") }
            if (-not $frpUrlFound) {
                $frpTail = ""
                try {
                    # frpc 把提示写在 stdout（如"访问密钥长度错误"），错误写在 stderr，两处都要看
                    # frpc 输出是 UTF-8；用系统默认编码（中文版是 GBK）读会变成"璁块棶…"这种乱码
                    $utf8 = New-Object System.Text.UTF8Encoding($false)
                    $frpTailLines = @()
                    foreach ($tailFile in @($FrpOut, $FrpErr)) {
                        if (Test-Path $tailFile) {
                            $frpTailLines += @([System.IO.File]::ReadAllLines($tailFile, $utf8) | Select-Object -Last 3)
                        }
                    }
                    $frpTail = (@($frpTailLines) | Where-Object { $_ }) -join " | "
                } catch { }
                Write-Note "SakuraFrp 隧道没起来（$frpTail），改走 Cloudflare" "SakuraFrp tunnel failed ($frpTail); using Cloudflare"
                if ($frpProc -and -not $frpProc.HasExited) { Stop-Tree $frpProc.Id }
                $frpProc = $null
            } else {
                Write-Step "验证 SakuraFrp 地址 $frpUrlFound ..." "Verifying $frpUrlFound ..."
                $frpProbe = $null
                try { $frpProbe = (& $VenvPython -c $probeCode $frpUrlFound 2>&1 | Select-Object -Last 1) } catch { }
                if ("$frpProbe".Trim() -eq "200") {
                    $url = $frpUrlFound.Trim()
                    $tunnelKind = "frp"
                    Write-Step "SakuraFrp 地址可用：$url" "SakuraFrp URL is healthy: $url"
                } else {
                    Write-Note "SakuraFrp 地址没通（$("$frpProbe".Trim())），改走 Cloudflare" "SakuraFrp URL failed ($("$frpProbe".Trim())); using Cloudflare"
                    if ($frpProc -and -not $frpProc.HasExited) { Stop-Tree $frpProc.Id }
                    $frpProc = $null
                }
            }
        }
    }

    # 下面整段是 Cloudflare（named → quick → 可选 Serveo）：-Frp 成功时 $url 已有值，整段跳过。
    if (-not $url) {
    # ---------- 2a. 有固定域名就先走 named tunnel ----------
    if ($NamedTunnel) {
        Write-Step "启动固定域名隧道（$NamedHost）..." "Starting the named tunnel for $NamedHost..."
        Remove-Item $TunnelOut, $TunnelErr -ErrorAction SilentlyContinue
        # 注意：named tunnel 不能带 --no-autoupdate（该版本 tunnel run 会静默退出，日志 0 字节）
        # --protocol http2：默认会协商成 quic，跨境时抖动明显（一次问答能从 5s 抖到 30s）；
        # http2 走 TCP，慢一点但稳。想换回 quic 就设 RAG_TUNNEL_PROTOCOL=quic。
        if (-not $env:RAG_TUNNEL_PROTOCOL) { $env:RAG_TUNNEL_PROTOCOL = "http2" }
        # RAG_TUNNEL_EDGE=4 让 cloudflared 只连 Cloudflare 的 IPv4 边缘节点：
        # 家宽/校园网的 IPv6 到边缘经常拥塞，走 IPv4 往往更稳（默认 auto）。
        # 用官方支持的环境变量 TUNNEL_EDGE_IP_VERSION 传，而不是命令行参数：
        # 该参数在不同版本里时而认得、时而被当成未知参数直接退出（2026.10.7 实测过一次连不上）。
        # 实测（2026-12-19 家宽，联通）：走 IPv6 边缘 6 次并行握手 0.6-8.6s 抖动很大；
        # 强制 IPv4 边缘后 5/6 次稳定在 0.74s。默认用 4，想改回自动就设 RAG_TUNNEL_EDGE=auto。
        if (-not $env:RAG_TUNNEL_EDGE) { $env:RAG_TUNNEL_EDGE = "4" }
        $env:TUNNEL_EDGE_IP_VERSION = $env:RAG_TUNNEL_EDGE
        $tunnel = Start-Process -FilePath $cloudflared `
            -ArgumentList @("tunnel", "run", "--protocol", $env:RAG_TUNNEL_PROTOCOL, "--url", "http://127.0.0.1:$Port", $NamedTunnel) `
            -WorkingDirectory $ProjectRoot -NoNewWindow `
            -RedirectStandardOutput $TunnelOut -RedirectStandardError $TunnelErr -PassThru
        # 跨境时建立 4 条边缘连接可能要 60-90 秒，45 秒太短会误判成失败
        $deadline = (Get-Date).AddSeconds(90)
        $connected = $false
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Milliseconds 500
            if (Test-Path $TunnelErr) {
                try { $text = Get-Content $TunnelErr -Raw -ErrorAction Stop } catch { $text = "" }
                if ($text -match "Registered tunnel connection") { $connected = $true; break }
            }
            if ($tunnel.HasExited) { break }
        }
        if ($connected) {
            Write-Step "验证固定域名 $NamedHost ..." "Verifying https://$NamedHost ..."
            $namedProbe = $null
            try { $namedProbe = (& $VenvPython -c $probeCode $NamedUrl 2>&1 | Select-Object -Last 1) } catch { }
            if ("$namedProbe".Trim() -eq "200") {
                $url = $NamedUrl
                $tunnelKind = "named"
                Write-Step "固定域名可用：$NamedUrl" "Named hostname is healthy: $NamedUrl"
            } else {
                Write-Note "固定域名没通（$("$namedProbe".Trim())），改回临时隧道" "Named hostname failed ($("$namedProbe".Trim())); falling back to a quick tunnel"
            }
        } else {
            $namedErr = ""
            try { $namedErr = ((Get-Content $TunnelErr -Tail 3 -ErrorAction Stop) -join " | ") } catch { }
            Write-Note "固定域名隧道没连上，改回临时隧道（$namedErr）" "Named tunnel did not connect; falling back to a quick tunnel ($namedErr)"
            try { $lastError = $namedErr } catch { }
        }
        if (-not $url) {
            if ($tunnel -and -not $tunnel.HasExited) { Stop-Tree $tunnel.Id }
            $tunnel = $null
        }
    }

    for ($attempt = 1; $attempt -le 3; $attempt++) {
        if ($url) { break }
        if ($attempt -gt 1) {
            $wait = 15 * ($attempt - 1)
            Write-Note "隧道没建成，$wait 秒后重试（第 $attempt/3 次）" "Tunnel attempt $attempt of 3 failed; retrying in ${wait}s"
            Start-Sleep -Seconds $wait
        }
        $url = $null
        Remove-Item $TunnelOut, $TunnelErr -ErrorAction SilentlyContinue
        $tunnel = Start-Process -FilePath $cloudflared `
            -ArgumentList @("tunnel", "--url", "http://127.0.0.1:$Port", "--no-autoupdate", "--protocol", $(if ($env:RAG_TUNNEL_PROTOCOL) { $env:RAG_TUNNEL_PROTOCOL } else { "http2" })) `
            -WorkingDirectory $ProjectRoot -NoNewWindow `
            -RedirectStandardOutput $TunnelOut -RedirectStandardError $TunnelErr -PassThru

        $deadline = (Get-Date).AddSeconds(60)
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Milliseconds 500
            foreach ($f in @($TunnelErr, $TunnelOut)) {
                if (-not (Test-Path $f)) { continue }
                try { $text = Get-Content $f -Raw -ErrorAction Stop } catch { continue }
                if (-not $text) { continue }
                # 用 [regex]::Match 而不是 -match + $Matches：后者在函数/循环里偶尔拿到 $null
                $m = [regex]::Match($text, $urlPattern)
                if ($m.Success -and ($notTunnel -notcontains $m.Groups["host"].Value.ToLower())) {
                    $url = $m.Value
                    break
                }
            }
            if ($url) { break }
            if ($tunnel.HasExited) {
                try { $lastError = (Get-Content $TunnelErr -Tail 6 -ErrorAction Stop) -join " | " } catch { }
                break
            }
        }
        if (-not $url) {
            if ($tunnel -and -not $tunnel.HasExited) { Stop-Tree $tunnel.Id }
            $tunnel = $null
            continue
        }

        # ---------- 3. 从公网侧验一次：DNS 必须真的解析出来，拿不到 200 就换一条隧道 ----------
        $url = $url.Trim()
        Write-Step "验证公网地址..." "Verifying the public URL..."
        $probe = $null
        try {
            $probe = (& $VenvPython -c $probeCode $url 2>&1 | Select-Object -Last 1)
        } catch { }
        if ("$probe".Trim() -eq "200") {
            Write-Step "公网访问正常（/health 200）" "Public URL is healthy (/health 200)"
            break
        }
        $probeError = "$probe".Trim()
        Write-Note "公网地址没生效（$probeError），换一条隧道重试" "Tunnel URL not reachable ($probeError); trying a new tunnel"
        try { $lastError = (Get-Content $TunnelErr -Tail 4 -ErrorAction Stop) -join " | " } catch { }
        if ($tunnel -and -not $tunnel.HasExited) { Stop-Tree $tunnel.Id }
        $tunnel = $null
        $url = $null
    }

    # ---------- 2b. Cloudflare 不可用时的兜底：Serveo（借本机 ssh，免费匿名隧道）----------
    # 默认**不再自动**回落到 Serveo：它的域名每次都不一样，一旦悄悄换了，之前发出去的地址
    # 就全失效了（2026-12-19 就是这样把演示地址换掉的）。确实想要兜底就加 -AllowServeo。
    if ($tunnelKind -ne "named") { $tunnelKind = "cloudflare" }
    $sshTunnel = $null
    if (-not $url -and -not $AllowServeo) {
        Write-Note "Cloudflare 没连上，且默认不再自动切到 Serveo（地址会变）" "Cloudflare failed; not falling back to Serveo (the URL would change)"
    } elseif (-not $url) {
        $sshExe = @(
            "C:\Program Files\Git\usr\bin\ssh.exe",
            "C:\Windows\System32\OpenSSH\ssh.exe"
        ) | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $sshExe) {
            $cmd = Get-Command ssh -ErrorAction SilentlyContinue
            if ($cmd) { $sshExe = $cmd.Source }
        }
        if ($sshExe) {
            Write-Note "Cloudflare 临时隧道不可用，改用 Serveo 兜底（本机 ssh）" "Cloudflare quick tunnel failed; falling back to Serveo (local ssh)"
            $ServeoOut = Join-Path $LogDir "serveo.out.log"
            $ServeoErr = Join-Path $LogDir "serveo.err.log"
            Remove-Item $ServeoOut, $ServeoErr -ErrorAction SilentlyContinue
            $sshTunnel = Start-Process -FilePath $sshExe `
                -ArgumentList @("-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
                    "-R", "80:localhost:$Port", "serveo.net") `
                -WorkingDirectory $ProjectRoot -NoNewWindow `
                -RedirectStandardOutput $ServeoOut -RedirectStandardError $ServeoErr -PassThru
            $serveoUrl = $null
            $deadline = (Get-Date).AddSeconds(40)
            while ((Get-Date) -lt $deadline) {
                Start-Sleep -Milliseconds 500
                foreach ($f in @($ServeoOut, $ServeoErr)) {
                    if (-not (Test-Path $f)) { continue }
                    try { $text = Get-Content $f -Raw -ErrorAction Stop } catch { continue }
                    if (-not $text) { continue }
                    $m = [regex]::Match($text, 'https://[A-Za-z0-9-]+\.serveousercontent\.com')
                    if ($m.Success) { $serveoUrl = $m.Value; break }
                }
                if ($serveoUrl) { break }
                if ($sshTunnel.HasExited) { break }
            }
            if ($serveoUrl) {
                $url = $serveoUrl.Trim()
                Write-Step "验证公网地址（Serveo）..." "Verifying the public URL (Serveo)..."
                $probe = $null
                try {
                    $probe = (& $VenvPython -c $probeCode $url 2>&1 | Select-Object -Last 1)
                } catch { }
                if ("$probe".Trim() -eq "200") {
                    Write-Step "公网访问正常（/health 200，通过 Serveo）" "Public URL is healthy (/health 200 via Serveo)"
                    $tunnelKind = "serveo"
                } else {
                    Write-Note "Serveo 验证失败（$("$probe".Trim())）" "Serveo verification failed ($("$probe".Trim()))"
                    if ($sshTunnel -and -not $sshTunnel.HasExited) { Stop-Tree $sshTunnel.Id }
                    $sshTunnel = $null
                    $url = $null
                }
            } else {
                if ($sshTunnel -and -not $sshTunnel.HasExited) { Stop-Tree $sshTunnel.Id }
                $sshTunnel = $null
            }
        } else {
            Write-Note "本机没有 ssh，Serveo 兜底也用不了" "No ssh found; Serveo fallback unavailable"
        }
    }
    }  # end if (-not $url)：Cloudflare 整段结束

    # ---------- 2N. -Frp 成功时，顺带把固定域名通道也拉起来 ----------
    # 理由：Sakura 的地址是 host:port，用户记不住；ragzzdx.bond 那条 named tunnel 虽然慢
    # 一两秒，但地址不变、有 HTTPS，适合当"正式入口"。两条同时跑，互不影响。
    if ($Frp -and $url -and $NamedTunnel -and $NamedHost) {
        if ($cloudflared) {
            Write-Note "顺带拉起固定域名通道 $NamedHost（慢一点，但地址不变）" "Also starting the fixed-domain channel $NamedHost"
            if (-not $env:RAG_TUNNEL_PROTOCOL) { $env:RAG_TUNNEL_PROTOCOL = "http2" }
            if (-not $env:RAG_TUNNEL_EDGE) { $env:RAG_TUNNEL_EDGE = "4" }
            $env:TUNNEL_EDGE_IP_VERSION = $env:RAG_TUNNEL_EDGE
            Remove-Item $TunnelOut, $TunnelErr -ErrorAction SilentlyContinue
            $namedProc = Start-Process -FilePath $cloudflared `
                -ArgumentList @("tunnel", "run", "--protocol", $env:RAG_TUNNEL_PROTOCOL, "--url", "http://127.0.0.1:$Port", $NamedTunnel) `
                -WorkingDirectory $ProjectRoot -NoNewWindow `
                -RedirectStandardOutput $TunnelOut -RedirectStandardError $TunnelErr -PassThru
        }
    }

    if (-not $url) {
        $hint = ""
        if ($NamedTunnel) {
            $hint = "`n固定域名隧道 $NamedHost 没连上——地址没变，只是 cloudflared 到 Cloudflare 边缘的连接没建立起来（跨境线路抖动）。" +
                    "`n  ① 直接再双击一次本启动器（多数情况第二次就通）；② 想强制走 IPv4 边缘：先 set RAG_TUNNEL_EDGE=4 再启动；" +
                    "`n  ③ 现场急用可以先跑「一键公网 -LanOnly」做校园网直连。`n  （默认不会自动切到 Serveo；确实想要就加 -AllowServeo）"
        } elseif ($lastError -match "429|Tunnelstore") {
            $hint = "`nCloudflare 对免费临时隧道限流了（429 Tunnelstore request failed）——限流按「出口公网 IP」算，校园网/Wi-Fi 的出口常被很多人共用，过几分钟再点往往还是 429；把电脑切到手机热点（换一个出口 IP）再双击本启动器通常立刻就能建起 Cloudflare 隧道，有自己域名则可改用 named tunnel 彻底避开限流。" +
                    "`n  ① 过几分钟再点一次；② 换手机热点再试；③ 实在急就先在局域网演示（http://<本机IP>:$Port/）。"
        } elseif ($probeError -match "dns") {
            $hint = "`nCloudflare 给了临时地址，但域名解析不出来（NXDOMAIN）——这是 Cloudflare 临时隧道那一侧没把域名放出来。" +
                    "`n  ① 过几分钟再点一次（我刚重试了 3 条都不通）；② 换手机热点再试；③ 实在急就先在局域网演示（http://<本机IP>:$Port/）。"
        }
        throw "没能建起可用的公网隧道。$hint`n最后一段 cloudflared 输出：$lastError`n详见：$TunnelErr"
    }

    # ---------- 4. 记录状态、展示地址 ----------
    Set-Content -Path $UrlFile -Value $url -Encoding UTF8
    [ordered]@{
        server_pid  = if ($server) { $server.Id } else { 0 }
        tunnel_pid  = if ($tunnel) { $tunnel.Id } elseif ($frpProc) { $frpProc.Id } elseif ($sshTunnel) { $sshTunnel.Id } else { 0 }
        tunnel_kind = $tunnelKind
        model_pid   = if ($model) { $model.Id } else { 0 }
    heartbeat_pid = if ($heartbeat) { $heartbeat.Id } else { 0 }
    named_pid     = if ($namedProc) { $namedProc.Id } else { 0 }
        url         = $url
        started_at  = (Get-Date).ToString("s")
    } | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

    try { Set-Clipboard -Value $url } catch { }

    Write-Host ""
    Write-Host "================================================================" -ForegroundColor DarkGray
    Write-Host "  公网地址（已复制到剪贴板）" -ForegroundColor White
    Write-Host "  $url" -ForegroundColor Green
    Write-Host "================================================================" -ForegroundColor DarkGray
    if ($tunnelKind -eq "serveo") {
        Write-Host "  通道     Serveo 兜底（Cloudflare 临时隧道暂时不可用）" -ForegroundColor Yellow
    } elseif ($tunnelKind -eq "named") {
        Write-Host "  通道     固定域名 named tunnel（$NamedTunnel）——地址不会变" -ForegroundColor Green
    } elseif ($tunnelKind -eq "frp") {
        Write-Host "  通道     SakuraFrp 隧道 $frpIds（港澳/海外节点，免备案）" -ForegroundColor Green
    }
    if ($namedProc) {
        Write-Host "  固定域名 https://$NamedHost （同时开着，慢 1-2 秒但地址不变）" -ForegroundColor Green
    }
    Write-Host "  入口     $url（访客按钮在登录页，只开放问答）" -ForegroundColor Gray
    $credFile = Join-Path $LogDir "credentials.txt"
    if (Test-Path $credFile) {
        Write-Host "  部门/管理账号口令见 $credFile（logs 不入库，别贴进群里）" -ForegroundColor Gray
    } else {
        Write-Host "  部门/管理账号：python scripts\manage_users.py list（口令在 init 时打印过一次）" -ForegroundColor Gray
    }
    Write-Host "  收工     删掉 logs\tunnel-url.txt 与这条 URL，临时域名不会一直有效" -ForegroundColor Gray
    Write-Host ""
    if ($SkipModel) {
        Write-Host "  回答模型：settings.yaml 默认（无 Key 时是 mock）" -ForegroundColor Gray
    } else {
        Write-Host "  回答模型：Qwen3-4B-Instruct-2507（本机 llama.cpp，约 49 token/s）" -ForegroundColor Gray
    }
    Write-Host "  第一次检索要加载 reranker，慢一点属正常。" -ForegroundColor Gray
    if ($heartbeat) {
        Write-Host "  心跳屏   已推送状态到 RAG-HB（板子不在也照常问答）" -ForegroundColor Gray
    }
    if ($reusedModel) {
        Write-Host "  注意：本地模型是之前就开着的，关闭本窗口不会关掉它。" -ForegroundColor Yellow
    }
    if ($reusedServer) {
        Write-Host "  注意：本地服务是之前就开着的，关闭本窗口只关隧道。" -ForegroundColor Yellow
    }
    if (-not $reusedServer -or -not $reusedModel) {
        Write-Host "  关闭本窗口（或 Ctrl+C）= 本次启动的进程一起退出。" -ForegroundColor Yellow
    }
    Write-Host ""

    if (-not $NoBrowser) {
        try { Start-Process $url } catch { }
    }

    # ---------- 5. 守着，直到窗口被关 / Ctrl+C / 任一进程退出 ----------
    while ($true) {
        if ($frpProc -and $frpProc.HasExited) { Write-Note "SakuraFrp 隧道进程已退出，演示结束" "The SakuraFrp tunnel process exited - demo finished"; break }
        if ($tunnel -and $tunnel.HasExited) { Write-Note "隧道进程已退出，演示结束" "The tunnel process exited - demo finished"; break }
        if ($sshTunnel -and $sshTunnel.HasExited) { Write-Note "Serveo 隧道进程已退出，演示结束" "The Serveo tunnel process exited - demo finished"; break }
        if ($server -and $server.HasExited) { Write-Note "本地服务已退出，演示结束" "The local service exited - demo finished"; break }
        if ($model -and $model.HasExited) { Write-Note "本地模型进程已退出，演示结束" "The local model process exited - demo finished"; break }
        if ($heartbeat -and $heartbeat.HasExited) {
            Write-Note "心跳屏进程退出了（问答不受影响）；想恢复就重新开一个窗口" "Heartbeat monitor exited (service unaffected)"
            $heartbeat = $null
        }
        if ($namedProc -and $namedProc.HasExited) {
            Write-Note "固定域名通道退出了（$NamedHost 暂时打不开，Sakura 地址仍可用）" "Fixed-domain channel exited ($NamedHost unavailable, Sakura URL still works)"
            $namedProc = $null
        }
        Start-Sleep -Milliseconds 800
    }
}
finally {
    Write-Host ""
    Write-Step "正在清理..." "Stopping everything..."
    if ($frpProc -and $frpProc.Id) { Stop-Tree $frpProc.Id }
    if ($tunnel -and $tunnel.Id) { Stop-Tree $tunnel.Id }
    if ($sshTunnel -and $sshTunnel.Id) { Stop-Tree $sshTunnel.Id }
    if ($server -and $server.Id) { Stop-Tree $server.Id }
    if ($model -and $model.Id) { Stop-Tree $model.Id }
    if ($heartbeat -and $heartbeat.Id) { Stop-Tree $heartbeat.Id }
    if ($namedProc -and $namedProc.Id) { Stop-Tree $namedProc.Id }
    if (-not $LanOnly) { Remove-Item $PidFile, $UrlFile -ErrorAction SilentlyContinue }
    Write-Step "已退出" "Bye"
}
