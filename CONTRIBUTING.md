# 参与 RayLab 开发

感谢你帮助改进 RayLab。修正文档中的命令、提供可以复现的最小几何，或补充一个有解析解的光学测试，都能帮助其他用户判断结果是否可信。

## 报告问题

先在 [Issues](https://github.com/White8848/RayLab-OSS/issues) 搜索类似问题。下列信息有助于其他人复现和定位问题。

- RayLab 版本或提交号、操作系统、CPU 或 GPU 型号、请求的后端及实际后端。命令行结果见 `result.json` 中的 `summary.backend`。
- 从空白工作台开始的操作步骤或完整命令、预期结果和实际结果。数值问题请附单位、光线数、种子、像素数、评价区与可接受误差。
- 尽量从[合成镜面](examples/mirror.py)或「仿真 → 基础算例…」复现。涉及硬件差异时，补充同一输入在 `--backend cpu` 下的结果。

公开提交前请主动检查附件。工程包可能包含完整模型、配光和材料数据，日志及 JSON 也可能带有本机路径。只提交有权公开的最小示例，请勿上传客户文件、账户信息或密钥。

## 代码入口

| 想修改的部分 | 从这里开始 |
| --- | --- |
| 工作台、三维视图和交互 | [boot.py](boot.py)、[assembly_studio.py](assembly_studio.py)、[assembly_plot.py](assembly_plot.py) |
| STEP 导入、材料与光源 | [step_loader.py](step_loader.py)、[assembly.py](assembly.py)、[light_sources.py](light_sources.py) |
| 接收器与评价区 | [transport_config.py](transport_config.py)、[surface_receiver.py](surface_receiver.py)、[sight_roi.py](sight_roi.py) |
| 计算设备与原生内核 | [compute_device.py](compute_device.py)、[assembly_gpu.py](assembly_gpu.py)、[native/](native/) |
| 自适应采样和批量计算 | [adaptive_trace.py](adaptive_trace.py)、[raylab_ai/study.py](raylab_ai/study.py) |
| 工程格式、CLI 和 MCP | [raylab_ai/schema.py](raylab_ai/schema.py)、[raylab.py](raylab.py)、[mcp_server.py](mcp_server.py) |

## 验证改动

按[源码运行说明](README.md#从源码运行)安装依赖并编译 CPU 内核。激活虚拟环境后，在仓库根目录运行以下检查。

```sh
python -X utf8 boot.py --self-test
python -X utf8 -m unittest discover -s tests -v
python -X utf8 raylab.py --help
```

- 修改追迹内核后重新执行 `python build.py cpu`。优先使用有解析解的场景，检查单位、光通量守恒和误差范围。可参考 [基础光学基准](tests/test_physics.py) 和 [装配传输测试](tests/test_transport.py)。
- 仅构建 CPU 时，部分 Metal 测试会跳过。Windows 上选择对应测试后端可设置 `RAYLAB_TEST_BACKEND`（基础算例）和 `RAYLAB_TEST_ASSEMBLY_BACKEND`（装配）。GPU 测试需要先[构建对应内核](docs/build.md)。
- 修改工程格式时，用 `python -X utf8 raylab_ai/schema.py` 重新生成 [JSON Schema](ai/schemas/)，对照 `python -X utf8 raylab.py schema project` 的运行时定义，并验证新旧工程的读写。
- 修改界面时，使用合成数据截取前后对照图，注明平台。涉及设备或平台差异时，请注明实际测试范围和跳过的项目。

## 提交 Pull Request

从 `main` 创建分支，让每个 Pull Request 集中处理一个问题。说明变更原因、复现步骤、测试命令和结果。若数值发生变化，请说明比较条件和误差来源。

[.gitignore](.gitignore) 默认排除未列出的文件以保护本地数据。新增源文件或文档时，请只放行需要的路径，用 `git status --short --untracked-files=all` 和 `git diff --cached` 检查提交内容。避免强制添加整个目录。贡献的代码需要能按项目的 [GPL-3.0-only 许可证](LICENSE) 发布。
