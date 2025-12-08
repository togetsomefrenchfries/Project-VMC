# ============================================================================
# Windows Server 2025 ECS 快速配置指南
# 用于运行 VMC (Variational Monte Carlo) Python 代码
# ============================================================================

## 方法 1：使用自动化脚本（推荐）

### 步骤 1：连接到 ECS
```powershell
# 使用远程桌面或 PowerShell 远程连接到你的 ECS
```

### 步骤 2：下载并运行配置脚本
```powershell
# 在 PowerShell 中运行（管理员权限）
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force

# 下载脚本（方法A：如果能访问GitHub）
Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile "$env:TEMP\python-installer.exe"

# 或者手动上传 setup_ecs_windows.ps1 到 ECS，然后运行
.\setup_ecs_windows.ps1
```

---

## 方法 2：一步一步手动配置

### 步骤 1：安装 Python
```powershell
# 下载 Python 3.11
$url = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
$output = "$env:TEMP\python-installer.exe"
Invoke-WebRequest -Uri $url -OutFile $output

# 安装 Python（静默安装，添加到PATH）
Start-Process -FilePath $output -ArgumentList "/quiet", "InstallAllUsers=1", "PrependPath=1" -Wait

# 刷新环境变量
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine")
```

### 步骤 2：配置 pip 镜像源（中国加速）
```powershell
# 创建配置目录
$pipDir = "$env:APPDATA\pip"
New-Item -ItemType Directory -Path $pipDir -Force

# 创建配置文件（使用阿里云镜像）
@"
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com
timeout = 120
"@ | Out-File -FilePath "$pipDir\pip.ini" -Encoding utf8 -Force

# 升级 pip
python -m pip install --upgrade pip
```

### 步骤 3：安装依赖包
```powershell
# 安装所有必需的包
python -m pip install numpy==1.24.3 matplotlib==3.7.2 scipy==1.11.2 numba==0.58.0
```

### 步骤 4：验证安装
```powershell
python -c "import numpy, matplotlib, scipy, numba; print('All packages installed successfully!')"
```

### 步骤 5：创建工作目录并上传代码
```powershell
# 创建工作目录
mkdir C:\VMC
cd C:\VMC

# 上传你的 Task4-adam-denoise-5cpu.py 到这个目录
# 可以使用 WinSCP、FileZilla 或远程桌面直接复制
```

### 步骤 6：运行代码
```powershell
cd C:\VMC
python Task4-adam-denoise-5cpu.py
```

---

## 方法 3：超级简化的单行命令（复制粘贴即可）

**在 PowerShell（管理员）中运行：**

```powershell
Set-ExecutionPolicy RemoteSigned -Force; Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile "$env:TEMP\py.exe"; Start-Process -FilePath "$env:TEMP\py.exe" -ArgumentList "/quiet", "InstallAllUsers=1", "PrependPath=1" -Wait; $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine"); New-Item -ItemType Directory -Path "$env:APPDATA\pip" -Force | Out-Null; @"
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com
"@ | Out-File -FilePath "$env:APPDATA\pip\pip.ini" -Encoding utf8 -Force; python -m pip install --upgrade pip; python -m pip install numpy matplotlib scipy numba; mkdir C:\VMC; Write-Host "Environment setup complete! Upload your Python file to C:\VMC" -ForegroundColor Green
```

---

## 后台运行（防止SSH断开）

### 方法A：使用 Start-Process（简单）
```powershell
cd C:\VMC
Start-Process python -ArgumentList "Task4-adam-denoise-5cpu.py" -RedirectStandardOutput "output.log" -RedirectStandardError "error.log" -NoNewWindow

# 查看实时输出
Get-Content output.log -Wait

# 查看错误日志
Get-Content error.log -Wait
```

### 方法B：使用 nohup 风格（推荐）
```powershell
cd C:\VMC

# 创建后台运行脚本
@"
cd C:\VMC
python Task4-adam-denoise-5cpu.py > output.log 2> error.log
"@ | Out-File -FilePath run_vmc.ps1 -Encoding utf8

# 后台运行
Start-Job -FilePath .\run_vmc.ps1 -Name VMC_Job

# 查看任务状态
Get-Job

# 查看输出
Receive-Job -Name VMC_Job -Keep

# 停止任务（如果需要）
Stop-Job -Name VMC_Job
Remove-Job -Name VMC_Job
```

### 方法C：使用 Windows 计划任务（最稳定）
```powershell
cd C:\VMC

# 创建计划任务（立即运行一次）
$action = New-ScheduledTaskAction -Execute "python" -Argument "C:\VMC\Task4-adam-denoise-5cpu.py" -WorkingDirectory "C:\VMC"
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddSeconds(10)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName "VMC_Calculation" -Action $action -Trigger $trigger -Settings $settings

# 查看任务状态
Get-ScheduledTask -TaskName "VMC_Calculation"

# 查看输出（在C:\VMC目录下会生成结果文件）
```

---

## 监控运行状态

### 查看 CPU 使用率
```powershell
# 实时监控（应该看到2个核心100%）
while ($true) { 
    Get-Counter '\Processor(_Total)\% Processor Time' | Select-Object -ExpandProperty CounterSamples | Select-Object CookedValue
    Start-Sleep 2 
}
```

### 查看 Python 进程
```powershell
Get-Process python | Select-Object Id, CPU, WorkingSet64, StartTime
```

### 查看输出文件大小（判断是否在运行）
```powershell
# 每10秒查看一次输出文件大小
while ($true) {
    Get-ChildItem C:\VMC\*.log, C:\VMC\*.json -ErrorAction SilentlyContinue | 
    Select-Object Name, Length, LastWriteTime
    Start-Sleep 10
}
```

---

## 结果文件

运行完成后，会在 `C:\VMC` 目录生成以下文件：

```
C:\VMC\
├── Task4-adam-denoise-5cpu.py          # 你的代码
├── H2_scan_progress_parallel.json       # 最终合并结果
├── H2_scan_progress_parallel_forward.json   # Forward方向结果
├── H2_scan_progress_parallel_backward.json  # Backward方向结果
├── H2_potential_curve_final.npz         # NumPy格式的完整数据
└── 图形文件 (如果显示了的话)
```

---

## 下载结果文件到本地

### 方法A：远程桌面直接复制

### 方法B：使用 PowerShell 压缩后下载
```powershell
# 在 ECS 上压缩结果
cd C:\VMC
Compress-Archive -Path *.json, *.npz -DestinationPath C:\VMC_Results.zip

# 然后通过远程桌面或文件传输工具下载 C:\VMC_Results.zip
```

### 方法C：使用 SCP（需要安装 OpenSSH）
```powershell
# 在本地电脑运行
scp username@your_ecs_ip:C:/VMC/*.json ./
scp username@your_ecs_ip:C:/VMC/*.npz ./
```

---

## 故障排除

### 问题1：Python 未找到
```powershell
# 手动添加到 PATH
$env:Path += ";C:\Program Files\Python311;C:\Program Files\Python311\Scripts"
```

### 问题2：pip 下载很慢
```powershell
# 检查镜像源配置
Get-Content $env:APPDATA\pip\pip.ini

# 如果没有，重新配置
@"
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com
"@ | Out-File -FilePath "$env:APPDATA\pip\pip.ini" -Encoding utf8 -Force
```

### 问题3：内存不足
```powershell
# 检查内存使用
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-Process python | Select-Object WorkingSet64

# 如果内存不足，可以修改代码中的采样数
# n_samples_opt=5000 改为 n_samples_opt=3000
```

### 问题4：进程卡住
```powershell
# 强制结束 Python 进程
Get-Process python | Stop-Process -Force

# 重新运行
cd C:\VMC
python Task4-adam-denoise-5cpu.py
```

---

## 预计运行时间和资源

- **运行时间**：15-30分钟（取决于CPU性能）
- **CPU使用**：2核心 100%
- **内存使用**：约 600MB - 1GB
- **磁盘空间**：<100MB

---

## 推荐的 ECS 配置

- **CPU**：2核或以上（代码使用2核并行）
- **内存**：2GB或以上
- **操作系统**：Windows Server 2019/2022/2025
- **磁盘**：40GB即可
- **网络**：公网IP（用于下载Python和依赖）

---

## 完整流程总结

```powershell
# 1. 一键配置环境（复制这整段）
Set-ExecutionPolicy RemoteSigned -Force
Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile "$env:TEMP\py.exe"
Start-Process -FilePath "$env:TEMP\py.exe" -ArgumentList "/quiet", "InstallAllUsers=1", "PrependPath=1" -Wait
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine")
mkdir "$env:APPDATA\pip" -Force
'[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com' | Out-File "$env:APPDATA\pip\pip.ini" -Encoding utf8
python -m pip install --upgrade pip
python -m pip install numpy matplotlib scipy numba
mkdir C:\VMC
cd C:\VMC

# 2. 上传你的 Task4-adam-denoise-5cpu.py 到 C:\VMC

# 3. 后台运行
Start-Process python -ArgumentList "Task4-adam-denoise-5cpu.py" -RedirectStandardOutput "output.log" -RedirectStandardError "error.log" -NoNewWindow

# 4. 查看实时进度
Get-Content output.log -Wait

# 5. 完成后下载结果
Compress-Archive -Path *.json, *.npz -DestinationPath C:\VMC_Results.zip
```

就这么简单！🚀
