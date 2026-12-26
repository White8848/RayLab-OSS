# 构建与计算设备

[返回 RayLab](../README.md) · [CPU 版源码安装](../README.md#从源码运行) · [开发测试](../CONTRIBUTING.md)

日常开发只需编译 CPU 内核。下文介绍如何制作安装包、使用打包后的 Python 运行脚本及验证 GPU。

## 使用安装版运行命令行

安装 [Windows 或 Mac 版](../README.md#下载安装包) 后，在包含 `project.json` 及其依赖的工程目录执行以下命令。每次运行都使用新目录，第二次可把 `run-001` 改为 `run-002`。如果希望使用 GPU，可先用 `devices` 查看可用设备，再将 `--backend cpu` 改为 `--backend auto` 或指定后端。

**Windows PowerShell**（默认安装位置）

```powershell
$R = Join-Path $env:LOCALAPPDATA 'Programs\RayLab Beta'
& "$R\runtime\python.exe" -X utf8 "$R\raylab.py" devices
& "$R\runtime\python.exe" -X utf8 "$R\raylab.py" run .\project.json --backend cpu --out .\results\run-001 --progress
```

**macOS 终端**

```sh
R=/Applications/RayLab.app/Contents/Resources
"$R/python/bin/python3.12" -B "$R/app/raylab.py" devices
"$R/python/bin/python3.12" -B "$R/app/raylab.py" run ./project.json --backend cpu --out ./results/run-001 --progress
```

桌面端选择 **仿真 → 计算设备…** 保存偏好，重新运行后生效。命令行在 `result.json` 的 `summary.backend` 记录实际后端，`summary.backend_note` 记录切换原因。源代码中的选择顺序和设备要求见 [compute_device.py](../compute_device.py)。

| 后端 | 使用条件和限制 |
| --- | --- |
| CPU | 装配内核采用双精度追迹和累加。适合需要核对 GPU 结果的场景。 |
| OptiX、CUDA | Windows x64，需兼容的 NVIDIA 显卡、驱动和已构建的内核。当前装配代码筛选 OptiX 计算能力 ≥ 7.5、CUDA ≥ 6.0，设备还需通过运行时检查。 |
| Metal | Apple M4 或更新芯片上的装配仿真，需另行编译或使用安装版。基础算例使用 CPU。单精度追迹和定点累加对极薄结构、接触面、掠入射或远离原点的几何较敏感。 |

Mac 工作台会用合成镜面场景进行自检。自检或调度失败时，工作台会退回 CPU 并说明原因。显式指定 `--backend metal` 的命令行任务会在不可用时报错。可以直接在终端比较相同场景的 CPU 和 GPU 结果。

```sh
/Applications/RayLab.app/Contents/MacOS/RayLab --metal-self-test
```

输出包含设备名、耗时、速度比和光通量差异。速度比只描述本次合成场景。

## 构建 Windows x64 安装包

仓库维护者可手动触发 [Build Windows x64 installer](../.github/workflows/windows.yml)。工作流会编译内核、执行测试，在临时目录安装并卸载，再上传安装程序及 SHA-256 文件。没有 NVIDIA 显卡时，检查覆盖 PTX 入口和桥接库加载，显卡上的实际追迹需要在兼容设备上另测。

本地构建请使用**新的 Git 工作副本**、Python 3.12 x64、可从 PATH 调用的 Unicode NSIS 3（`makensis.exe`）。[windows_inputs.py](../packaging/windows_inputs.py) 会联网下载并校验 Zig 0.13、CUDA 12.8 组件、OptiX 9 头文件和 CPython 3.12.10 嵌入式压缩包。遇到已有的 `work/compiler/ziglang`、`vendor/optix` 等目标时会停止，以免覆盖开发工具。

在仓库根目录的 PowerShell 中执行。下列命令假定已激活一个空的 Python 3.12 虚拟环境。

```powershell
$env:PYTHONUTF8 = '1'
python packaging/windows_inputs.py
python -m pip download --require-hashes --only-binary=:all: -r packaging/wheels.lock -d work/release/wheels
python -m pip install --no-index --find-links work/release/wheels --require-hashes -r packaging/wheels.lock
$env:ZIG_EXE = (Resolve-Path work/compiler/ziglang/zig.exe).Path
python build.py all
python packaging/build_metal.py
$env:RAYLAB_TEST_REQUIRE_REFERENCE = '1'
$env:RAYLAB_TEST_ASSEMBLY_BACKEND = 'cpu'
$env:QT_QPA_PLATFORM = 'offscreen'
python -X utf8 -m unittest discover -s tests -v
```

在 Windows 上，`packaging/build_metal.py` 生成同源的 C++ 参考内核，供 CPU 上的对照测试使用。确认测试通过后再继续。

```powershell
python packaging/stage.py work/release work/release/stage
$release = (Resolve-Path work/release).Path
makensis "/DSTAGE=$release\stage" "/DOUTPUT=$release\RayLab-setup.exe" packaging/setup.nsi
python packaging/windows_check.py "$release\RayLab-setup.exe"
Get-FileHash "$release\RayLab-setup.exe" -Algorithm SHA256
```

[暂存脚本](../packaging/stage.py)根据 Git 跟踪的文件清单和指定的本机构建产物装配新目录，核对运行环境与依赖的哈希，生成逐文件卸载清单。生成的 Windows 安装程序未签名。测试会确认许可文件随包安装、工作台能启动、STEP 能导入、CPU 表面照度与通量一致，并检查卸载过程是否保留用户文件。

## 构建 Apple 芯片 Mac 磁盘映像

使用 Apple 芯片 Mac 和 Xcode。构建时需要联网下载并校验 arm64 Python 和 [macOS 依赖](../packaging/macos.lock)。在仓库根目录运行下面两种方式之一。

```sh
/usr/bin/python3 -B packaging/macos.py
```

如果本机缺少离线 Metal 编译工具，可以打包着色器源码，在进程首次使用 Metal 时编译并复用。

```sh
/usr/bin/python3 -B packaging/macos.py --runtime-metal
```

[构建脚本](../packaging/macos.py)会编译 CPU 与 Metal 内核，执行本地临时签名（未经 Apple 公证），运行测试，挂载只读映像并检查启动与 STEP 仿真。产物位于 `dist/`，包含 DMG 和 SHA-256 文件。相同版本的 DMG 已存在时，脚本会停止。自动化流程见 [Build Apple Silicon disk image](../.github/workflows/macos.yml)。

仅需从源码试用 Metal 时，在完成 [CPU 安装](../README.md#从源码运行)后，运行 `python packaging/build_metal.py`，再用 `python -X utf8 boot.py --metal-self-test` 检查。源代码构建也可传 `--runtime-metal` 给 `build_metal.py`。
