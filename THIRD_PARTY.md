# RayLab 第三方组件说明

RayLab 自有代码使用 GNU General Public License version 3 only（`GPL-3.0-only`）。完整条款在同目录的 `LICENSE`。项目源码和构建脚本可从 [White8848/RayLab-OSS](https://github.com/White8848/RayLab-OSS) 获取。

第三方组件由各自的作者和维护者提供，保留原有版权及许可。下表列出主要依赖与上游入口。构建所用的完整 Python 包版本和校验值见 [Windows 锁文件](https://github.com/White8848/RayLab-OSS/blob/main/packaging/wheels.lock)及 [macOS 锁文件](https://github.com/White8848/RayLab-OSS/blob/main/packaging/macos.lock)。

| 组件 | 在 RayLab 中的用途 | 许可或来源 |
| --- | --- | --- |
| [CPython](https://www.python.org/downloads/source/) | Python 运行环境 | [Python 许可及附带软件声明](https://docs.python.org/3/license.html)。Mac 构建使用 [python-build-standalone](https://github.com/astral-sh/python-build-standalone)。 |
| [PyQt5](https://pypi.org/project/PyQt5/5.15.10/) | 桌面界面和 Qt 绑定 | 本项目使用 [Riverbank 提供的 GPL v3 版本](https://www.riverbankcomputing.com/software/pyqt/intro)。 |
| [Qt 5](https://www.qt.io/) | 窗口、绘图及平台插件 | 通过 [PyQt5-Qt5](https://pypi.org/project/PyQt5-Qt5/) 提供，包元数据标注 [LGPL v3](https://www.gnu.org/licenses/lgpl-3.0.html)。参阅 [Qt 源码归档](https://download.qt.io/archive/qt/5.15/)。 |
| [cadquery-ocp-novtk](https://pypi.org/project/cadquery-ocp-novtk/) | STEP 读取与几何处理 | OCP 绑定使用 Apache-2.0。底层 [Open CASCADE Technology](https://dev.opencascade.org/resources/licensing) 有独立许可及例外条款。 |
| [NumPy](https://github.com/numpy/numpy)、[Numba](https://github.com/numba/numba)、[llvmlite](https://github.com/numba/llvmlite) | 数组、几何和数值运算 | BSD 系列许可，随包提供的数学库和编译组件另有声明。 |
| [Matplotlib](https://matplotlib.org/stable/project/license.html) | 分布图、剖面和图像导出 | Matplotlib 项目许可及附带组件声明。 |
| [jsonschema](https://github.com/python-jsonschema/jsonschema) | 工程、配方和任务校验 | MIT。 |

Windows 版运行库位于 `runtime/`，Mac 应用内位于 `Contents/Resources/python/`。Python 包的版本、授权信息和随附声明可在 `site-packages` 下相应的 `.dist-info` 目录中查看。重新分发安装包时，请一并检查实际包含的库、字体、插件和运行时的许可文件。

## 构建工具与可选加速

Windows 构建使用 [Zig](https://ziglang.org/) 和 [NSIS](https://nsis.sourceforge.io/)。GPU 构建另用 [NVIDIA CUDA 和 NVRTC](https://developer.nvidia.com/cuda-toolkit) 及 [OptiX 头文件](https://github.com/NVIDIA/optix-dev)。下载来源和校验值记录在 [windows_inputs.py](https://github.com/White8848/RayLab-OSS/blob/main/packaging/windows_inputs.py)。macOS 构建使用 Apple 的 Xcode 与 Metal 工具。工具包和设备驱动各自的授权条款独立于 RayLab 的许可证。
