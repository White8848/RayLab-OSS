# RayLab quick start

[中文主页](../README.md) · [Download](#download-raylab) · [Build guide (中文)](build.md) · [License](../LICENSE)

RayLab is a desktop and command-line tool for non-sequential Monte Carlo ray tracing. Use it to see where light lands on a part, measure how much reaches a detector, and compare design changes. The interface is in Chinese. This guide includes the labels you will see on screen.

## Download RayLab

[RayLab 0.1.0 Beta 5](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.5) includes Python, Qt, STEP support and the CPU solver. Once installed, skip to [your first simulation](#trace-your-first-rays-without-a-cad-file).

| Platform | Installer | How to install | Checksum |
| --- | --- | --- | --- |
| Windows x64 | [Download EXE](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-windows-x64-setup.exe) | Run the installer and open **RayLab Beta** from Start. | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-windows-x64-setup.exe.sha256) |
| macOS 14 or later, Apple silicon | [Download DMG](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-macOS-arm64.dmg) | Open the disk image and drag **RayLab** to Applications. Experimental Metal acceleration requires M4 or newer. | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-macOS-arm64.dmg.sha256) |

The Windows installer is unsigned. The Mac app has an ad hoc signature and has not been notarized by Apple. Your system may block the first launch. Compare the SHA-256 digest with the value on the [release page](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.5) before installing.

## Build the CPU version from source

Use 64-bit Python 3.12 on Windows x64 or an Apple Silicon Mac (macOS 14 or later, M4 or newer). The CPU build needs no GPU toolkit. After installing the dependencies you can run simulations offline. Clone the repository and enter its root directory.

```sh
git clone https://github.com/White8848/RayLab-OSS.git
cd RayLab-OSS
```

**Windows PowerShell** with Python 3.12 on PATH

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --target work/compiler ziglang==0.13.0
```

**Apple Silicon Mac** with native arm64 Python and Xcode Command Line Tools

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On either platform, build the native CPU kernel and check startup. The self-test exits without opening a window. Use `python -X utf8 boot.py` to launch the desktop app.

```sh
python build.py cpu
python -X utf8 boot.py --self-test
```

## Trace your first rays without a CAD file

1. In the empty workbench, select **仿真 → 基础算例…** (Simulation → Basic examples). A conical reflector opens in a separate window and automatically traces one million rays from a 100 lm source.
2. Open **照度分布** (Illuminance) and hover over the map to read lux. Select **中心截面** (Center profile) to see how quickly the light falls off away from the center.
3. Note **接收效率** (the fraction of emitted flux reaching the detector). In the left panel, change **模型类型** (Model type) from **锥形反射杯** (Conical reflector) to **自由空间** (Free space).
4. Press **F5** on Windows or **⌘R** on Mac. With the default parameters on the CPU, the reflector delivers about **68.20%** of the emitted flux to the detector, compared with **55.43%** in free space. Check the center profile to see where the extra light lands.

## Run a STEP assembly

Return to the main workbench. Drag in a `.step` or `.stp` file, or use **文件 → 导入 STEP / NPZ…** (File → Import). RayLab starts with opaque parts and an external light source. Review the following settings under **光学** (Optics) before running.

| Menu item | What to check |
| --- | --- |
| **零件材料** | Assign each part its optical properties, especially transparent components. Hiding a part only changes the view. |
| **RGB 光源** | Confirm the emitter position, direction, intensity and angular distribution. |
| **接收器** | Check the detector axis, position, width and region of interest. Dimensions are in millimeters. |
| **追迹设置** | Set the ray count and sampling mode. Start with a small run to check alignment. |

To map light on a part, right-click a CAD face, choose **设为面接收器…** (Set as face receiver) and enable **入射照度分布** (Incident illuminance). Place the main detector beyond the selected faces because it terminates rays. Run again and inspect **三维模型** (3D model). A ray can strike several faces, so adding their fluxes can count the same light more than once.

For a portable copy, use **文件 → 导出 AI 工程包…** (File → Export AI project bundle). An ordinary project JSON references the mesh and any external source files. Keep those files together when moving the project.

## Compare two mirrors from the command line

Run these commands from the repository root with the virtual environment active. The [example generator](../examples/mirror.py) builds a 45° mirror that redirects light from −X toward +Y. Each run uses the same seed and 500,000 rays per RGB channel. The second run changes only the reflectance of part 0. Choose fresh output directories each time.

```sh
python -X utf8 examples/mirror.py work/mirror
python -X utf8 raylab.py validate work/mirror/project.json
python -X utf8 raylab.py run work/mirror/project.json --backend cpu --out work/run-001
python -X utf8 raylab.py run work/mirror/project.json --backend cpu --set materials.0.rho=0.5 --out work/run-002
python -X utf8 raylab.py compare work/run-001 work/run-002
```

Typical CPU results for the circular region of radius 10 mm are shown below. Efficiency uses the entire detector.

| Reflectance | Mean luminance | Luminance uniformity (P10/P90) | Efficiency |
| --- | ---: | ---: | ---: |
| 0.90 | 274.47 cd/m² | 29.88% | 81.97% |
| 0.50 | 152.48 cd/m² | 29.88% | 45.54% |

The lower reflectance reduces mean luminance by about 44.4% while leaving the shape of the light pattern nearly unchanged. The comparison reports `converged: false` because both runs use a fixed ray count. To assess sampling error, repeat with independent seeds or use adaptive sampling.

Open `luminance.png` for a visual check and `result.json` for the actual backend, warnings and metrics. The mirror’s own incident illuminance (lx) is under `incident_results`. The detector luminance (cd/m²) is under `summary.mean_cd_m2`. Check `energy.json` for absorbed, escaped and truncated flux. Keep each run directory intact so that `compare` can verify the files.

The [full build](build.md) offers optional NVIDIA CUDA and OptiX on Windows and experimental Metal acceleration for assemblies on Mac. Select **仿真 → 计算设备…** (Simulation → Compute device). For thin parts, touching surfaces or grazing rays, cross-check GPU results on the CPU. Validate material and source parameters against measurements before relying on a design prediction.
