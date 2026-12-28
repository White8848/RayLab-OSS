# RayLab quick start

[中文主页](../README.md) · [Download](#download-raylab) · [Build guide (中文)](build.md) · [License](../LICENSE)

RayLab is a desktop and command-line tool for non-sequential Monte Carlo ray tracing. Use it to see where light lands on a part, measure how much reaches a detector, and compare design changes. The interface is in Chinese. This guide includes the labels you will see on screen.

## Download RayLab

[RayLab 0.1.0 Beta 8](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.8) includes Python, Qt, STEP support and the CPU solver. Once installed, skip to [your first simulation](#trace-your-first-rays-without-a-cad-file).

| Platform | Installer | How to install | Checksum |
| --- | --- | --- | --- |
| Windows x64 | [Download EXE](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-windows-x64-setup.exe) | Run the installer and open **RayLab Beta** from Start. | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-windows-x64-setup.exe.sha256) |
| macOS 14 or later, Apple silicon | [Download DMG](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-macOS-arm64.dmg) | Open the disk image and drag **RayLab** to Applications. Experimental Metal acceleration requires M4 or newer. | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-macOS-arm64.dmg.sha256) |

The Windows installer is unsigned. The Mac app has an ad hoc signature and has not been notarized by Apple. Your system may block the first launch. Compare the SHA-256 digest with the value on the [release page](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.8) before installing.

In Beta 8, click **停止仿真** or press **Esc** to stop a trace. Fixed runs show progress and keep the last result when stopped. Adaptive runs keep only complete batches. Closing the window stops the trace and prompts you to save unsaved edits. Click the version number to check for updates. Automatic downloads are off by default.

## Create a project

Choose **新建工程** (New project). Press **Ctrl+N** on Windows or **⌘N** on Mac.

- Choose **空白工程** to edit the light sources, detector and sampling settings. You can save and reopen this draft in the desktop app. Drag in a STEP, STP or NPZ model before running a simulation. Check lamp and detector positions after import. The app fits default positions to the model and keeps custom positions and arrays.
- Choose **透光平板** (transparent plate) or **45° 反射镜** (mirror), then press **F5** or **⌘R** to run without a CAD file.

An asterisk marks unsaved work. **Ctrl+S** chooses a location on first save, then updates the same file in its original format. Use **Ctrl+Shift+S** (Save As) to make a copy or switch formats. Use **⌘** in place of Ctrl on Mac.

- **Beta 7 and later** default to `.raylab` for new projects and Save As. Open or drag a `.raylab` or `.json` project into the workbench. A single `.raylab` ZIP file holds `project.json`, the NPZ mesh if present, and any referenced light distribution, ray and LightTools reference files. After saving, the workbench uses those copies. Changes to the original files do not sync automatically. Keep the original STEP and simulation results separately.
- The **Beta 6 installers** support JSON projects only. To share a `.raylab` project with a Beta 6 user, save it as `.json`. The workbench copies the bundled dependencies alongside the JSON. You can also open an existing JSON project and save a `.raylab` copy.

## Manage and exchange materials

Press **Ctrl+M** (**⌘M** on Mac) to open **材料库** (Material library), even without a project. Search the built-in presets or create a named material and select **保存到个人库** (Save to personal library). Presets are illustrative assumptions. A blank RGB cell inherits the general value, while zero is an explicit override.

Choose **公开数据** (Open data) for 47 offline [RefractiveIndex.INFO](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21) records including 16 optical plastics entries. Click the source link to inspect the sample and original references. **按波长取值** (Sample by wavelength) previews dispersion and updates the RGB indices and available absorption values. Default RGB wavelengths are 630, 530 and 460 nm. The general value uses 587.6 nm. Sampling stays within both the source range and 400–700 nm. The three-channel light source stays unchanged.

For 19 records with extinction data, RayLab converts k to absorption with μa = 4πk/λ using λ in mm. Missing absorption defaults to zero and resampling preserves manually entered absorption in that case. Scattering and roughness default to zero. Calibrate these assumptions for the actual part and check the thickness when using film measurements.

Use **导入材料** (Import) to preview JSON or UTF-8 CSV files and select rows. For duplicate names you can keep both, skip or replace. **导出材料** (Export) can save the current edit, personal library, project materials, demo presets, optical plastics or all open data. Open catalog exports use the defaults. Current edits and projects retain sampled values, source ID and RGB wavelengths. Editing a wavelength in a file does not recalculate the optical properties. Older builds may reject the optional reference fields.

To assign a material, select the target part first, open the library and choose **应用到零件** (Apply to part). Saving the project stores a copy of the parameters and the source name. Existing face rules stay with the part. Future library edits do not change saved projects.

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

To select several faces, choose **接收器 → 连续选面**. Click each face to add it, or click it again to remove it from the selection. Choose the measurements and click **应用所选** to apply them together. **Esc** cancels the pending selection. Double-click an illuminance row to inspect the projection or isolate the 3D surface. Check the face number in the export menu before saving a CSV.

To move a project, copy the `.raylab` file or keep the JSON and its dependencies together with their relative paths intact. The command line, MCP and AI recipes still use JSON. After adding a model, save as `.json` or use **文件 → 导出 AI 工程包…** (File → Export AI project bundle) to create a folder with `project.json` and its dependencies.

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
