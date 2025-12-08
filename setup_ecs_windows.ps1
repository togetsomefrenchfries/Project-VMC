# ============================================================================
# Windows Server 2025 ECS 环境配置脚本
# 用于运行 VMC (Variational Monte Carlo) Python 代码
# ============================================================================

Write-Host "============================================================================" -ForegroundColor Cyan
Write-Host "开始配置 ECS 环境 - VMC 项目" -ForegroundColor Cyan
Write-Host "============================================================================" -ForegroundColor Cyan

# 设置执行策略
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force

# ============================================================================
# 1. 安装 Python 3.11
# ============================================================================
Write-Host "`n[步骤 1/5] 安装 Python 3.11..." -ForegroundColor Green

$pythonUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
$pythonInstaller = "$env:TEMP\python-installer.exe"

# 如果在中国，使用镜像源
Write-Host "正在下载 Python 3.11.9..." -ForegroundColor Yellow
Invoke-WebRequest -Uri $pythonUrl -OutFile $pythonInstaller

# 静默安装 Python
Write-Host "正在安装 Python..." -ForegroundColor Yellow
Start-Process -FilePath $pythonInstaller -ArgumentList "/quiet", "InstallAllUsers=1", "PrependPath=1", "Include_test=0" -Wait

# 刷新环境变量
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

# 验证安装
Write-Host "验证 Python 安装..." -ForegroundColor Yellow
python --version

# ============================================================================
# 2. 升级 pip 并配置中国镜像源
# ============================================================================
Write-Host "`n[步骤 2/5] 配置 pip 镜像源..." -ForegroundColor Green

# 创建 pip 配置目录
$pipConfigDir = "$env:APPDATA\pip"
if (-not (Test-Path $pipConfigDir)) {
    New-Item -ItemType Directory -Path $pipConfigDir -Force | Out-Null
}

# 配置使用阿里云镜像（中国速度快）
$pipConfig = @"
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com
timeout = 120
"@

$pipConfig | Out-File -FilePath "$pipConfigDir\pip.ini" -Encoding utf8 -Force

Write-Host "已配置 pip 使用阿里云镜像源" -ForegroundColor Yellow

# 升级 pip
Write-Host "升级 pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# ============================================================================
# 3. 安装必需的 Python 包
# ============================================================================
Write-Host "`n[步骤 3/5] 安装 Python 依赖包..." -ForegroundColor Green

# 依赖列表
$packages = @(
    "numpy==1.24.3",
    "matplotlib==3.7.2",
    "scipy==1.11.2",
    "numba==0.58.0"
)

Write-Host "将安装以下包：" -ForegroundColor Yellow
$packages | ForEach-Object { Write-Host "  - $_" -ForegroundColor Cyan }

# 批量安装
foreach ($package in $packages) {
    Write-Host "`n正在安装 $package ..." -ForegroundColor Yellow
    python -m pip install $package --no-cache-dir
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ $package 安装成功" -ForegroundColor Green
    } else {
        Write-Host "✗ $package 安装失败" -ForegroundColor Red
    }
}

# ============================================================================
# 4. 验证安装
# ============================================================================
Write-Host "`n[步骤 4/5] 验证安装..." -ForegroundColor Green

$verificationScript = @"
import sys
print(f'Python版本: {sys.version}')
print(f'Python路径: {sys.executable}')
print('\n已安装的包:')
try:
    import numpy as np
    print(f'  ✓ NumPy {np.__version__}')
except:
    print('  ✗ NumPy 未安装')

try:
    import matplotlib
    print(f'  ✓ Matplotlib {matplotlib.__version__}')
except:
    print('  ✗ Matplotlib 未安装')

try:
    import scipy
    print(f'  ✓ SciPy {scipy.__version__}')
except:
    print('  ✗ SciPy 未安装')

try:
    import numba
    print(f'  ✓ Numba {numba.__version__}')
except:
    print('  ✗ Numba 未安装')

print(f'\nCPU核心数: {__import__("os").cpu_count()}')
"@

$verificationScript | python

# ============================================================================
# 5. 创建工作目录
# ============================================================================
Write-Host "`n[步骤 5/5] 创建工作目录..." -ForegroundColor Green

$workDir = "C:\VMC"
if (-not (Test-Path $workDir)) {
    New-Item -ItemType Directory -Path $workDir -Force | Out-Null
    Write-Host "已创建工作目录: $workDir" -ForegroundColor Yellow
} else {
    Write-Host "工作目录已存在: $workDir" -ForegroundColor Yellow
}

# ============================================================================
# 完成
# ============================================================================
Write-Host "`n============================================================================" -ForegroundColor Cyan
Write-Host "环境配置完成！" -ForegroundColor Green
Write-Host "============================================================================" -ForegroundColor Cyan

Write-Host "`n下一步操作：" -ForegroundColor Yellow
Write-Host "1. 将你的 Task4-adam-denoise-5cpu.py 上传到: $workDir" -ForegroundColor White
Write-Host "2. 打开 PowerShell，进入工作目录：" -ForegroundColor White
Write-Host "   cd $workDir" -ForegroundColor Cyan
Write-Host "3. 运行代码：" -ForegroundColor White
Write-Host "   python Task4-adam-denoise-5cpu.py" -ForegroundColor Cyan
Write-Host "`n4. 可选：使用 nohup 后台运行（保持SSH断开后继续）：" -ForegroundColor White
Write-Host "   Start-Process python -ArgumentList 'Task4-adam-denoise-5cpu.py' -RedirectStandardOutput output.log -RedirectStandardError error.log -NoNewWindow" -ForegroundColor Cyan

Write-Host "`n系统信息：" -ForegroundColor Yellow
Write-Host "  CPU核心数: $([System.Environment]::ProcessorCount)" -ForegroundColor Cyan
Write-Host "  内存: $([math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)) GB" -ForegroundColor Cyan
Write-Host "  Python路径: $(python -c 'import sys; print(sys.executable)')" -ForegroundColor Cyan
Write-Host "  工作目录: $workDir" -ForegroundColor Cyan

Write-Host "`n提示：" -ForegroundColor Yellow
Write-Host "  - 代码会使用2个CPU核心并行运行" -ForegroundColor White
Write-Host "  - 预计运行时间：15-30分钟" -ForegroundColor White
Write-Host "  - 结果会保存在工作目录中" -ForegroundColor White
Write-Host "  - 可以使用 Get-Content output.log -Wait 查看实时日志" -ForegroundColor White

Write-Host "`n============================================================================" -ForegroundColor Cyan
