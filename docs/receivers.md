# 在 CAD 面上测量光通量和照度

[返回 RayLab](../README.md) · [复现 45° 镜面实验](../README.md#复现镜面实验)

如果关心有多少光到达一个零件，先测面光通量。如果关心光集中在哪里，再看入射照度分布。要评估观察者从某个方向看到的明暗，请在主屏上设置观察条件并查看亮度。

## 选择接收面

1. 导入带 CAD 面号的 STEP 或 RayLab 网格。左键拖动旋转，右键拖动平移，滚轮缩放，按 **F** 适配窗口。
2. 右键单击实体面（Mac 也可按住 Control 单击）。菜单会显示零件名称和编号，命中的整张 CAD 面会高亮。选择 **设为面接收器…**。也可以右键单击工程树里的零件，选 **在模型上选接收面…**，再左键单击实体面。按 **Esc** 退出。
3. 按需勾选「光通量与表面吸收量（lm）」或「入射照度分布（lx）」。可在不同零件上重复选择，新面会加入现有列表。剖切填充、自动修补面和已设为「忽略」的零件无法用作接收器。
4. 将主出射屏放在所有照度面的外侧，留出空气间距。光线到达主屏后会结束追迹。按 **F5** 或 **⌘R** 重新计算，在底部「接收器」页检查各面。
5. 修改或移除时，右键选择 **编辑面接收器…**，取消相应勾选。也可以在 **光学校核 → 介质、接触与接收器… → 接收与监测** 集中管理。使用 LightTools 平面对标时，将主屏投影面设为主面。

面光通量统计整张 CAD 面的双向、多次命中。同一条光线经过几张面，甚至反复击中同一张面，都可能被多次记录。检查系统光通量平衡请使用 `energy.json` 中的 `emitted`、`captured`、`escaped`、`absorbed` 和 `truncated`，不要把监测面的读数相加。

## 三维表面和主屏投影

RayLab 根据所选面沿接收轴的几何跨度自动决定如何采样。

| | 三维表面 | 主屏投影 |
| --- | --- | --- |
| 适用几何 | 斜面、侧壁、曲面，轴向跨度大于 0.0001 mm | 垂直接收轴的平面，轴向跨度不超过 0.0001 mm |
| 统计范围 | 整个表面的双向入射，多次命中会累加 | 沿接收轴正向入射且落入主屏投影范围的光 |
| 空间位置 | 三角网格上每个面元的实际位置，投影重叠的部分也能区分 | 使用主屏中心、边长和评价区，投影范围外保留零件原色 |
| 读取方式 | 面元光通量除以实际面积得到 lx，均值、变异系数和分位数按面积加权 | 在规则网格上查看二维分布和剖面 |

三维模型下方可切换「入射照度」「面光通量」「面吸收量」或「关闭叠加」。照度模式在所有可见接收面上共用色标，指向接收面可在左侧读数。光通量和吸收量模式用一种颜色表示一整张面的总量。叠加时默认隐藏光路，可在下拉框选择抽样条数。改变工程参数后需重算，或撤销修改，才能恢复叠加。

要保存三维表面数据，可右键单击已计算的面，或选择 **导出结果 → 三维表面照度**。CSV 按面元给出世界坐标、面积、照度和光通量。

## 分辨率与噪声

每边像素数为 N 时，每个三维表面分配 N² 个面元。每个有效三角形至少需要一个面元。曲率高时可用「精细导入 STEP」减小几何近似误差，如分辨率不足则提高 N。光线数固定时，提高分辨率会减少每个面元收到的样本，噪声可能随之增大。

最多可选 512 个照度面，合计上限为 16,777,216 个采样单元。每面 128 × 128 时最多 512 面，512 × 512 时最多 64 面，2048 × 2048 时最多 4 面。

## 用 Python 复核面光通量

工程 JSON 用 `incident_face` 记录首个照度面，`extra_incident_faces` 顺序保存其余面。完整命令行输出中，`result.json` 的 `incident_results` 与 `fields.npz` 的 `incident_faces`、`incident_grids` 使用相同顺序。`incident_faces[j]` 是零件号、CAD 面号，二者从 0 开始。

含三维表面时，`incident_surface_mask[j]` 标出该面。需要将 `incident_grids[j]` 展平，再与 `surface_{j}_xyz_mm` 和 `surface_{j}_area_mm2` 逐项配对。二维索引在这里仅用于存储，没有主屏横纵坐标的含义。纯主屏投影结果可以没有 `incident_surface_mask`。

先执行[镜面实验](../README.md#复现镜面实验)，在仓库根目录用 Python 运行以下代码。1 lx 等于 1 lm/m²，将 mm² 换算成 m² 后即可积分。

```python
import json
from pathlib import Path

import numpy as np

run = Path("work/run-001")
report = json.loads((run / "result.json").read_text(encoding="utf-8"))
with np.load(run / "fields.npz", allow_pickle=False) as fields:
    for j, face in enumerate(report["incident_results"]):
        if face.get("mapping") != "surface":
            continue
        lux = fields["incident_grids"][j].ravel()
        area = fields[f"surface_{j}_area_mm2"]
        flux = (lux @ area) * 1e-6
        np.testing.assert_allclose(flux, face["flux_lm"], rtol=1e-6)
        print(fields["incident_faces"][j], f"{flux:.6f} lm")
```

镜面实验中零件 0 的面 0 约为 **0.377790 lm**。这是反射前入射到镜面的光通量。主屏接收约 **0.321880 lm**，其中绝大部分来自镜面反射，另有少量直射光。两部分可在 `energy.json` 的 `reflected_flux` 和 `direct_flux` 中查看。
