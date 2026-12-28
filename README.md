# 光迹 RayLab

[下载安装包](#下载安装包) · [第一次仿真](#第一次仿真) · [从源码运行](#从源码运行) · [复现镜面实验](#复现镜面实验) · [English quick start](docs/quickstart.en.md) · [GPL-3.0-only](LICENSE)

RayLab 是一款用于照明设计的**非序列蒙特卡洛光线追迹**工具。导入 STEP 装配，设置光源和材料，就能查看光线在零件间的传播路径、曲面上的照度，以及从指定方向看到的亮度。桌面工作台和命令行共用装配求解器，可以先在界面里调整设计，再用脚本批量比较方案。

## 下载安装包

[RayLab 0.1.0 Beta 8 发布说明](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.8) · [所有版本](https://github.com/White8848/RayLab-OSS/releases)

Beta 8 支持在追迹中按 **Esc** 停止，或直接关闭窗口。固定光线数模式会显示实时进度。点击左上角版本号可检查更新，自动下载安装包默认关闭。

两个安装包都包含 Python、Qt、STEP 导入组件、CPU 内核与[离线材料库](#材料库与导入导出)。安装后可直接[新建工程](#新建和保存工程)，选择透光平板或 45° 反射镜试跑。

| 系统 | 下载安装包 | 安装与启动 | 校验文件 |
| --- | --- | --- | --- |
| Windows x64 | **[下载 Windows 版（EXE）](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-windows-x64-setup.exe)** | 运行安装程序，从开始菜单打开 **RayLab Beta**。 | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-windows-x64-setup.exe.sha256) |
| macOS 14 及以上 · Apple 芯片 | **[下载 Mac 版（DMG）](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-macOS-arm64.dmg)** | 打开磁盘映像，将 **RayLab** 拖入「应用程序」。实验性 Metal 加速需要 M4 或更新芯片。 | [SHA-256](https://github.com/White8848/RayLab-OSS/releases/download/v0.1.0-beta.8/RayLab-0.1.0-beta.8-macOS-arm64.dmg.sha256) |

Windows 安装程序未签名，Mac 应用采用本地临时签名，未经 Apple 公证。系统可能阻止首次启动。安装前请将下载文件的 SHA-256 与[发布页](https://github.com/White8848/RayLab-OSS/releases/tag/v0.1.0-beta.8)上的值核对。

![RayLab 工作台显示 45° 镜面上的入射照度、抽样光路、主屏亮度和光通量统计](docs/workbench.png)

*图中的光从右侧射向 45° 反射镜，再转向上方的接收屏。镜面上的颜色表示入射照度（lx），右下角是主屏亮度（cd/m²）。画面只显示 48 条抽样光路，统计使用了 150 万条光线。*

## 新建和保存工程

在工作台点击 **新建工程** 或按 **Ctrl+N**（Mac 用 **⌘N**），输入名称后选择起始模型。

| 起始模型 | 下一步 |
| --- | --- |
| 空白工程 | 先设置光源、接收器和追迹参数，可随时保存草稿。按 **Ctrl+I** 或拖入 STEP、STP、NPZ 添加第一个模型，即可设置材料并运行。 |
| 透光平板 | 按 **F5**（Mac 用 **⌘R**）查看光线穿过 2 mm 厚平板后的分布，改变折射率再比较。 |
| 45° 反射镜 | 直接运行即可观察反射光路，查看镜面入射照度与主屏亮度。 |

首次导入会根据模型尺寸和光轴调整仍为默认值的单灯位置、接收面位置、边长和评价区半径。自定义坐标和阵列位置会保留，请在仿真前核对。对已有模型的工程，导入会切换到新的工程。

标题中的 **\*** 表示有未保存的内容。**Ctrl+S** 首次保存时选择文件，之后按原格式更新该文件。**Ctrl+Shift+S** 另存为副本，可切换格式。Mac 将 Ctrl 换成 ⌘。

- **从 Beta 7 起**，新建工程和另存为时默认使用 `.raylab`。这是一个 ZIP 文件，内含 `project.json`、已有的 NPZ 网格以及工程引用的配光、光线和 LightTools 参考文件。保存后使用包内副本，原文件的后续修改不会自动同步。换电脑只需复制这一个文件。原始 STEP 和仿真结果需另行保存。
- **Beta 6 安装包** 只支持 JSON 工程。要与该版本共享工程，请在新版中将 `.raylab` 另存为 `.json`，工作台会把包内引用的文件复制到 JSON 旁。旧 JSON 仍可直接打开和保存，也可另存为 `.raylab`。

## 材料库与导入导出

在 **光学 → 材料库**（**Ctrl+M**，Mac 用 **⌘M**）中，即使没有打开工程，也能搜索、新建和交换材料。可按来源和透光类型筛选。公开数据和 15 种演示预设分组显示，后者仅供试算。

### 使用公开光学数据

选择「公开数据」即可离线使用 [RefractiveIndex.INFO](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21) 的 47 条记录。光学塑料组有 16 条，覆盖 PMMA、PC、PS、PET、PVC、PEI、SAN、ZEONEX E48R、NAS-21 和 Optorez 1330。另有薄膜与聚合物、硅胶与光学胶、光刻胶、光学玻璃。搜索「亚克力」可比较不同来源的 PMMA。点击材料名称下方的来源链接可在线查阅对应记录和原始文献。

1. 选择与实际样品相近的材料。19 条记录有消光系数 k，按 μa = 4πk/λ 换算吸收系数，λ 用 mm。其余记录只提供折射率，吸收默认取 0。散射、扩散粉和粗糙度都默认取 0。这些默认值需要按样品校准。薄膜参数用于厚件时请核对吸收和厚度。
2. 点击「按波长取值…」查看折射率曲线。通用值以 587.6 nm 为参考，R、G、B 默认分别取 630、530、460 nm。可输入各通道实际使用的代表波长，单色可将三个输入设为相同值。取值范围限于原数据与 400–700 nm 的交集。色散公式直接计算，表格对 n 和 k 分别线性插值。
3. 点击「写入编辑区」替换分色折射率和可用的分色吸收值。缺少 k 时保留手填的吸收值。光源、通用值和散射参数均不变。RayLab 仍按 RGB 追迹，运行时使用保存的参数副本。

### 保存与交换

1. **编辑和复用**。选中预设或点击「新建材料」，填写名称、通用光学参数和 RGB 覆盖值。分色栏留空表示继承，填 0 表示显式设为零。点击「保存到个人库」。选中个人材料后，修改名称可保存副本或点击「更名」。
2. **赋给零件**。选中工程树中的目标零件，再打开材料库，可从个人材料、内置预设或当前工程中的其他零件复制参数。点击「应用到零件」，按 **F5**（Mac 用 **⌘R**）重算。零件名称、表面覆盖和装配关系会保留。保存工程时写入参数副本和来源材料名，之后更新个人库不会改变已保存的工程。
3. **导入**。点击「导入材料…」或拖入一个 JSON 或 CSV 到材料库窗口。预览并勾选材料，同名时默认保留两份，也可跳过或覆盖。确认导入会立即写入个人库。
4. **导出**。可选当前材料、个人库、当前工程、演示预设、公开光学塑料或全部公开数据。当前材料包含尚在编辑的值，整库与工程使用已保存或已应用的值，公开数据使用默认采样。文件不含零件网格和选面信息。

公开材料另保存来源编号和 RGB 波长。JSON 和工程用 `optical_ref`，CSV 用「来源编号」「R 波长 (nm)」「G 波长 (nm)」「B 波长 (nm)」四列。仅修改波长列不会重算参数，请用「按波长取值」重算。来源未知时仍可使用保存的光学参数。早期版本可能无法读取含来源字段的新文件。

推荐用 **JSON**（`RayLab.materials/1`）完整交换材料库。批量修改可先导出 **CSV** 作为模板，用 UTF-8 保存，一行一种材料。至少需要「材料名称」「材料类型」两列。类型可填「透光」「不透光」「忽略」。系数用 mm⁻¹，添加量用 ‰，反射率和镜面占比填 0 至 1。漫反射曲线列保存极角与相对光强的 JSON 数组。只导入一条角度曲线时，请使用不透光材料右侧的「导入曲线」。

个人库默认保存在用户数据目录下的 `data/user_materials.json`。将鼠标移到窗口左下角的提示上可查看完整路径。保存在个人库中的更改独立于工程的撤销和取消操作。

## 曲面自动优化

在三维视图中右键单击带面号的 CAD 平面，选择「曲面自动优化…」。可手绘轮廓或导入 DXF、CSV、TXT，设置壁厚、间距和优化区域。生成方案后，用独立采样检查照度或亮度变化，再保存为单独的工程。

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

**手头没有 CAD 文件也能试。** 可在起始页选择「新建工程」，也可选择 **仿真 → 基础算例…**。新窗口会自动追迹一个 100 lm 光源发出的 100 万条光线。

1. 在默认的「锥形反射杯」算例中，记下**接收效率**。打开「照度分布」，移动鼠标读取局部照度，再看「中心截面」上光斑从中心到边缘的变化。
2. 将「模型类型」改为「自由空间」，保留光源和接收器设置，按 **F5**（Mac 用 **⌘R**）重算。
3. 比较两次的接收效率和中心截面。按默认参数在 CPU 上运行，反射杯约有 **68.20%** 的光到达接收屏，自由空间约为 **55.43%**。再看中心截面，就能判断多收集的光主要落在哪里。

### 用自己的装配

| 步骤 | 在主工作台中操作 |
| --- | --- |
| 导入 | 拖入一个 `.step`、`.stp` 或 RayLab 网格 `.npz`。也可拖入 `.raylab` 或 `.json` 工程、JSON 配方。 |
| 设置材料与光源 | 新导入的零件默认为不透明，光源在装配外侧。给透光件指定折射率、吸收和散射参数，再核对光源的位置、方向、RGB 光强和配光。尺寸以 mm 计。 |
| 确定测量位置 | 在「RGB 光源」设置光轴，在「接收器」设置主屏位置和评价区。右键单击 CAD 面可设为面接收器。测多个面时，点「接收器 → 连续选面」，逐个单击后点「应用所选」。 |
| 运行与对比 | 按 **F5** 或 **⌘R**。通过「结果 → 固定本次结果并对比」保留基准，修改一项参数后重算，在「方案对比」页用同一色标看差异。 |
| 中途停止 | 单击「停止仿真」或按 **Esc**，当前计算小段结束后停止。固定光线数和三批复核保留上次结果，自动收敛只合并已完成的批次。直接关窗会先停止仿真，工程有更改时仍会询问是否保存。 |
| 保存与迁移 | 可直接复制 `.raylab`。JSON 工程通过路径引用网格和外部数据。迁移时请一同复制这些文件并保留相对路径，或用「文件 → 导出 AI 工程包…」生成独立目录。 |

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

命令行、MCP 和 AI 配方仍使用 JSON。空白草稿仅供桌面端编辑。添加模型后，可另存为 `.json` 或使用「导出 AI 工程包…」生成 `project.json` 和配套文件。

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
