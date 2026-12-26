# 光迹 RayLab

[下载安装包](#下载安装包) · [第一次仿真](#第一次仿真) · [从源码运行](#从源码运行) · [复现镜面实验](#复现镜面实验) · [English quick start](docs/quickstart.en.md) · [GPL-3.0-only](LICENSE)

RayLab 是一款用于照明设计的**非序列蒙特卡洛光线追迹**工具。导入 STEP 装配，设置光源和材料，就能查看光线在零件间的传播路径、曲面上的照度，以及从指定方向看到的亮度。桌面工作台和命令行共用装配求解器，可以先在界面里调整设计，再用脚本批量比较方案。

## 下载安装包

[RayLab 0.1.0 Beta 5 发布说明](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.5) · [所有版本](https://github.com/White8848/RayLab-OSS/releases)

两个安装包都包含 Python、Qt、STEP 导入组件和 CPU 内核，无需另装开发工具。安装后打开 **仿真 → 基础算例…** 即可[试跑第一个模型](#第一次仿真)。

| 系统 | 下载安装包 | 安装与启动 | 校验文件 |
| --- | --- | --- | --- |
| Windows x64 | **[下载 Windows 版（EXE）](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-windows-x64-setup.exe)** | 运行安装程序，从开始菜单打开 **RayLab Beta**。 | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-windows-x64-setup.exe.sha256) |
| macOS 14 及以上 · Apple 芯片 | **[下载 Mac 版（DMG）](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-macOS-arm64.dmg)** | 打开磁盘映像，将 **RayLab** 拖入「应用程序」。实验性 Metal 加速需要 M4 或更新芯片。 | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.5/RayLab-0.1.0-beta.5-macOS-arm64.dmg.sha256) |

Windows 安装程序未签名，Mac 应用采用本地临时签名，未经 Apple 公证。系统可能阻止首次启动。安装前请将下载文件的 SHA-256 与[发布页](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.5)上的值核对。

![RayLab 工作台显示 45° 镜面上的入射照度、抽样光路、主屏亮度和光通量统计](docs/workbench.png)

*图中的光从右侧射向 45° 反射镜，再转向上方的接收屏。镜面上的颜色表示入射照度（lx），右下角是主屏亮度（cd/m²）。画面只显示 48 条抽样光路，统计使用了 150 万条光线。*

## 从源码运行

使用 **64 位 Python 3.12**。首次安装需要联网获取依赖，完成后可离线计算。以下步骤构建 CPU 版，无需独立显卡或 GPU 工具包。

| 平台 | CPU 版构建环境 | 可选加速 |
| --- | --- | --- |
| Windows x64 | Python 3.12、Zig 0.13（下方命令会安装） | NVIDIA OptiX 或 CUDA |
| macOS 14 及以上，Apple M4 或更新芯片 | 原生 arm64 Python、Xcode 命令行工具 | 装配仿真可选实验性 Metal |

用 Git 克隆项目，或[下载源码 ZIP](https://github.com/White8848/RayLab-OSS/archive/refs/heads/main.zip) 后解压并进入源码目录。制作安装包时需要 Git 工作副本。

```sh
git clone https://github.com/White8848/RayLab-OSS.git
cd RayLab-OSS
```

**Windows · PowerShell**（先用 `python --version` 确认是 3.12）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --target work/compiler ziglang==0.13.0
```

**Apple 芯片 Mac · 终端**（原生 arm64 Python 和 Xcode 命令行工具）

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**两个平台**都在仓库根目录编译内核并启动。自检会在后台创建工作台、切换页面并退出，最后一行才会打开桌面窗口。

```sh
python build.py cpu
python -X utf8 boot.py --self-test
python -X utf8 boot.py
```

需要编译 GPU 内核、制作安装包或使用安装版内置的 Python 时，请参阅[构建与设备指南](docs/build.md)。

## 第一次仿真

**手头没有 CAD 文件也能试。** 工作台启动时是空白的，选择 **仿真 → 基础算例…**。新窗口会自动追迹一个 100 lm 光源发出的 100 万条光线。

1. 在默认的「锥形反射杯」算例中，记下**接收效率**。打开「照度分布」，移动鼠标读取局部照度，再看「中心截面」上光斑从中心到边缘的变化。
2. 将「模型类型」改为「自由空间」，保留光源和接收器设置，按 **F5**（Mac 用 **⌘R**）重算。
3. 比较两次的接收效率和中心截面。按默认参数在 CPU 上运行，反射杯约有 **68.20%** 的光到达接收屏，自由空间约为 **55.43%**。再看中心截面，就能判断多收集的光主要落在哪里。

### 用自己的装配

| 步骤 | 在主工作台中操作 |
| --- | --- |
| 导入 | 拖入一个 `.step`、`.stp` 或 RayLab 网格 `.npz`。已有工程或配方可直接拖入 `.json`。 |
| 设置材料与光源 | 新导入的零件默认为不透明，光源在装配外侧。给透光件指定折射率、吸收和散射参数，再核对光源的位置、方向、RGB 光强和配光。尺寸以 mm 计。 |
| 确定测量位置 | 在「接收器」中设置出射轴、主屏位置和评价区。要看零件上的光斑，右键单击 CAD 面，选择「设为面接收器…」，勾选「入射照度分布」。 |
| 运行与对比 | 按 **F5** 或 **⌘R**。通过「结果 → 固定本次结果并对比」保留基准，修改一项参数后重算，在「方案对比」页用同一色标看差异。 |
| 保存与迁移 | 普通保存会写入网格和外部光源文件的引用。换电脑时，用「文件 → 导出 AI 工程包…」打包依赖，或一同复制引用文件并保留相对路径。 |

主出射屏会终止光线追迹，请把它放在所有待测照度面的外侧并留出间距。隐藏零件只改变显示。同一条光线可以多次命中不同的面，直接相加会重复计量。详见[面接收器、三维叠加和数据导出](docs/receivers.md)。

## 复现镜面实验

**把镜面反射率从 90% 降到 50%，光斑会变得更均匀吗？** [示例脚本](examples/mirror.py) 用几何坐标生成一块 45° 平面镜。光沿 −X 方向入射，经镜面反射后转向 +Y。两次计算都使用种子 42，每个 RGB 通道追迹 50 万条光线，只改变零件 0 的总反射率 `rho`。

在[源码安装](#从源码运行)创建的虚拟环境中，从仓库根目录执行。生成器和每次 `run` 都需要新的输出目录，重复实验时请更换目录名。

```sh
python -X utf8 examples/mirror.py work/mirror
python -X utf8 raylab.py validate work/mirror/project.json
python -X utf8 raylab.py run work/mirror/project.json --backend cpu --out work/run-001
python -X utf8 raylab.py run work/mirror/project.json --backend cpu --set materials.0.rho=0.5 --out work/run-002
python -X utf8 raylab.py compare work/run-001 work/run-002
```

下表是 Windows CPU 的一次运行结果。亮度统计取主屏中心半径 10 mm 的圆形评价区，接收效率按整个主屏计算。

| 镜面反射率 | 平均亮度 | 亮度均匀度 P10/P90 | 主屏接收效率 |
| ---: | ---: | ---: | ---: |
| 90% | 274.47 cd/m² | 29.88% | 81.97% |
| 50% | 152.48 cd/m² | 29.88% | 45.54% |

平均亮度下降约 **44.44%**，均匀度基本不变。这块镜子的反射方向没有变，反射率把光斑各处的亮度近似按同一比例缩小，较暗区域和较亮区域的比值也就保持稳定。想复现上方截图，可在工作台打开 `work/mirror/project.json`，运行后将三维视图下方的光路数量选为「48 条光线」。

### 怎样读结果

| 文件 | 先看什么 |
| --- | --- |
| `result.json` | `summary` 记录实际后端、光线数、状态、亮度和均匀度。`incident_results` 按面列出入射通量与照度。 |
| `luminance.png`、`luminance.csv` | 查看亮度图和带毫米坐标的数值。两张自动色阶图可能看起来很相似，请同时核对色标和数值。 |
| `energy.json`、`diagnostics.json` | 核对发射光通量在接收、吸收、逸出和截断之间的分配，检查几何警告与截断比例。 |
| `fields.npz` | 读取亮度矩阵、评价区掩膜和各接收面的数据。[三维表面读取示例](docs/receivers.md#用-python-复核面光通量)演示如何由照度和面积还原光通量。 |

主屏亮度均匀度取评价区内各有效面元平均亮度的第 10 百分位数与第 90 百分位数之比。它对局部极值不敏感，检查小暗斑时还要看原图。示例采用固定光线数，`status` 为 `fixed`，所以 `compare` 返回 `converged: false`。评估采样误差时，可在「追迹设置」启用自动收敛，或用独立种子重复计算。仿真用于比较设计，实物预测仍需要实测材料和光源数据。

### 批量计算与自动化

- `python -X utf8 raylab.py --help` 列出命令。`inspect` 可检查模型与面号，`create` 可从 STEP 建立工程模板。零件和面从 0 编号。
- [工程](ai/schemas/project.schema.json)保存完整配置，[配方](ai/schemas/recipe.schema.json)基于已有工程覆盖参数，[任务](ai/schemas/task.schema.json)描述扫描或优化范围。使用 `sweep`、`optimize` 和 `resume` 分批求解。包含接触面或多接收器的工程，请用 `python -X utf8 raylab.py schema project` 查看当前内核支持的完整字段。
- `run --progress` 把进度写入标准错误，最终 JSON 写入标准输出。比较前请保持结果目录完整，`compare` 会校验文件、光源、观察条件和评价区。
- [MCP 服务](mcp_server.py)通过标准输入输出工作。将客户端启动命令设为 `python -X utf8 mcp_server.py --root <已有工作目录>`，只授予所需的工程目录。新建文件和运行输出放在该目录的 `runs/` 下。

## 常见问题

**为什么主屏一片黑？** 先检查光源是否开启、出射方向是否朝向接收屏，以及默认不透明材料是否挡住光路。再看 `energy.json` 中的吸收和逸出通量，区分光被吸收和光没有到达屏幕两种情况。

**选了 GPU，为什么结果显示 CPU？** 桌面端可在 **仿真 → 计算设备…** 查看偏好，实际后端和切换原因见状态栏与求解日志。命令行显式指定 `--backend cuda`、`optix` 或 `metal` 时，设备不可用会报错。薄壁、接触面和掠入射场景建议用 CPU 复核。

**启动日志在哪里？** Windows 默认在安装或源码目录的 `work/`，macOS 在 `~/Library/Application Support/RayLab/work/`。自检成功会写入 `startup.json`，启动异常可查看 `startup-error.log`。

## 参与开发

先阅读[贡献指南](CONTRIBUTING.md)了解代码结构、测试命令和问题复现方式。欢迎通过 [Issues](https://github.com/White8848/RayLab-OSS/issues) 反馈问题，优先提供可公开的合成算例。请勿上传客户 CAD、私有配光、实测数据或含本机路径的日志。

## 许可证

RayLab 自有代码按 **GNU General Public License v3.0 only**（`GPL-3.0-only`）发布，完整条款见 [LICENSE](LICENSE)。第三方组件保留各自的许可证，详见[第三方组件说明](THIRD_PARTY.md)。
