"""正视亮度图对比。仅做坐标插值和分区统计，不拟合旋转、镜像、平移或增益。

python compare_maps.py reference.csv --prediction simulation.npz --out comparison
预测图须为 +Y 视向、中心 X=Z=0 的 20 mm 方形接收面。其他接收面请使用工作台的外部参考对标。
CSV 第一行从第二列起为 X/mm，第一列从第二行起为 Z/mm，内部数值为 cd/m²。
"""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np


WIDTH = 20.
UNITS = "CSV 的列坐标 X 和行坐标 Z 须使用 mm，亮度须为 cd/m²。请确认光轴、视锥半角和驱动条件一致。"


def _reference(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gb18030")
    rows = list(csv.reader(StringIO(text), strict=True))
    if len(rows) < 3 or len(rows[0]) < 3 or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("CSV 须包含坐标表头及至少 2×2 个亮度值，所有行列数须相同")
    rows[0][0] = "0"
    try:
        a = np.asarray(rows, dtype=np.float64)
    except ValueError:
        raise ValueError("除左上角外，坐标和亮度均须为数值，不可含空值、文字或单位") from None
    if not np.isfinite(a).all() or (a[1:, 1:] < 0).any():
        raise ValueError("坐标和亮度须为有限数，亮度不能为负")
    return a[0, 1:], a[1:, 0], a[1:, 1:]


def _indices(axis, target, name, notes):
    delta = np.diff(axis)
    if not ((delta > 0).all() or (delta < 0).all()):
        raise ValueError(f"{name} 坐标须严格单调，不能重复或乱序")
    # 在有序坐标中查找邻点，返回原表索引。图像方位始终由实物坐标决定。
    order = np.argsort(axis)
    x = axis[order]
    lo, hi = float(target.min()), float(target.max())
    tol = 1e-7
    if lo < x[0] - tol or hi > x[-1] + tol:
        raise ValueError(f"参考图 {name} 范围 [{x[0]:g}, {x[-1]:g}] mm 未覆盖评价区像素中心 "
                         f"[{lo:g}, {hi:g}] mm，禁止外推")
    t = np.clip(target, x[0], x[-1])
    k = np.clip(np.searchsorted(x, t, side="right"), 1, len(x) - 1)
    gap = x[k] - x[k-1]
    weight = (t - x[k-1]) / gap
    distance = np.minimum(t - x[k-1], x[k] - t)
    largest_gap = float(gap.max())
    if largest_gap > 1.0000001:
        notes.append(f"参考图 {name} 方向的最大插值间距为 {largest_gap:.4g} mm，"
                     "超过 1 mm 面元边长，局部起伏可能被低估。请复核坐标单位。")
    info = dict(order="ascending" if delta[0] > 0 else "descending", count=len(x),
                reference_range_mm=[float(x[0]), float(x[-1])], roi_centers_mm=[lo, hi],
                max_interpolation_interval_mm=largest_gap,
                max_nearest_sample_offset_mm=float(distance.max()))
    return order[k-1], order[k], weight, info


def _prediction(path):
    with np.load(path, allow_pickle=False) as archive:
        if not {"luminance", "roi_mask"}.issubset(archive.files):
            raise ValueError("NPZ 缺少 luminance 或 roi_mask，不能使用照度 grid 替代亮度")
        image, mask = archive["luminance"], archive["roi_mask"]
    if image.ndim != 2 or image.shape != mask.shape or image.shape[0] != image.shape[1] or len(image) < 20:
        raise ValueError("亮度图与 ROI 须为同规格的正方形数组，20 mm 图像每边至少 20 像素")
    if (image.dtype.kind not in "fiu" or not np.isfinite(image).all() or (image < 0).any()
            or mask.dtype.kind not in "biuf" or not np.isin(mask, [0, 1]).all() or not mask.any()):
        raise ValueError("预测亮度须非负且有限，ROI 须为非空的 0/1 掩码")
    meta = Path(path).with_suffix(".json")
    angle = None
    if meta.exists():
        cfg = json.loads(meta.read_text(encoding="utf-8-sig"))
        center = np.asarray(cfg.get("detector", [0., 0., 0.]), dtype=float)
        if (cfg.get("axis", "+Y") != "+Y" or cfg.get("width", WIDTH) != WIDTH
                or cfg.get("pixels", len(image)) != len(image) or center.shape != (3,)
                or not np.allclose(center[[0, 2]], 0, atol=1e-8)):
            raise ValueError("同名 JSON 的几何或像素数不符。仅支持以 X=Z=0 为中心、20 mm 方形、+Y 视向的图")
        angle = cfg.get("angle")
    return image.astype(float), mask.astype(bool), angle


def _stats(values):
    p10, p90 = np.percentile(values, [10, 90])
    return dict(mean_cd_m2=float(values.mean()), p10_cd_m2=float(p10), p90_cd_m2=float(p90),
                p10_over_p90=float(p10 / p90) if p90 else None)


def compare(reference, prediction):
    """输出可序列化的统计摘要和二维面元差图。差值方向均为预测减参考。"""
    image, mask, angle = _prediction(prediction)
    x, z, raw = _reference(reference)
    n = len(image)
    centers = ((np.arange(n) + .5) / n - .5) * WIDTH
    row, col = np.nonzero(mask)
    notes = [UNITS]
    ix0, ix1, u, xinfo = _indices(x, centers[col], "X", notes)
    iz0, iz1, v, zinfo = _indices(z, centers[row], "Z", notes)
    ref = ((1-v) * ((1-u)*raw[iz0, ix0] + u*raw[iz0, ix1])
           + v * ((1-u)*raw[iz1, ix0] + u*raw[iz1, ix1]))
    pred = image[mask]
    # 与 assembly.roi_stats 对齐。仅统计面积覆盖率至少 55% 的 1 mm 方格。
    side = int(WIDTH)
    tile = np.floor((np.arange(n) + .5) * side / n).astype(int)
    index = tile[row] * side + tile[col]
    count = np.bincount(index, minlength=side**2)
    good = count >= max(1., .55 * (n / side)**2)
    if not good.any():
        raise ValueError("ROI 中没有满足覆盖门限的 1 mm 面元")
    a, b = [np.bincount(index, weights=values, minlength=side**2)[good] / count[good]
            for values in (ref, pred)]
    diff = b - a
    da = float(a.mean())
    db = float(b.mean())
    mae = float(np.mean(np.abs(diff)))
    if da <= 0 or db <= 0:
        notes.append("零平均亮度无法归一化，未定义的相对指标记为 null。")
    positive = a > 0
    metrics = dict(bias_cd_m2=float(diff.mean()), mae_cd_m2=mae,
                   rmse_cd_m2=float(np.sqrt(np.mean(diff**2))),
                   relative_mean_error_pct=100 * (db - da) / da if da else None,
                   relative_mae_pct=100 * mae / da if da else None,
                   mape_pct=float(100*np.abs(diff[positive] / a[positive]).mean()) if positive.any() else None,
                   mape_excluded_zero_tiles=int((~positive).sum()),
                   normalized_shape_rmse=float(np.sqrt(np.mean((b/db - a/da)**2))) if da and db else None)
    summary = dict(reference_csv=str(reference), prediction_npz=str(prediction),
                   detector_width_mm=WIDTH, pixel_pitch_mm=WIDTH / n, cone_half_angle_deg=angle,
                   coordinates=dict(X=xinfo, Z=zinfo), tile_mm=1., min_tile_coverage=.55,
                   retained_tiles=int(good.sum()), roi_pixels=len(row),
                   reference=_stats(a), prediction=_stats(b), errors=metrics,
                   reference_full_roi_mean_cd_m2=float(ref.mean()),
                   prediction_full_roi_mean_cd_m2=float(pred.mean()),
                   method="参考图双线性采样到 ROI 像素中心，再对保留面元等权统计。未旋转、镜像或拟合增益。",
                   definitions=dict(difference="预测减参考", relative_mean_error_pct="平均差除以参考均值，百分比",
                                    relative_mae_pct="绝对误差均值除以参考均值，百分比",
                                    mape_pct="非零参考面元逐项绝对百分比误差的平均值",
                                    normalized_shape_rmse="两图分别除以自身面元均值后再求均方根误差，无量纲"),
                   notes=notes)
    residual = np.full(side**2, np.nan)
    residual[good] = diff
    return summary, residual.reshape(side, side)


def _plot(residual, path):
    # 计算只依赖 NumPy，Matplotlib 仅用于输出带物理坐标和色标的 PNG。
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import colormaps
    figure = Figure(figsize=(7.4, 6.2), dpi=160, layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    bound = float(np.nanmax(np.abs(residual)))
    if not bound:
        bound = 1.
    cmap = colormaps["RdBu_r"].with_extremes(bad="#e0e4eb")
    image = ax.imshow(residual, origin="lower", extent=(-10, 10, -10, 10), interpolation="nearest",
                      cmap=cmap, vmin=-bound, vmax=bound)
    ax.set(xlabel="X (mm)", ylabel="Z (mm)", xticks=[-10, -5, 0, 5, 10], yticks=[-10, -5, 0, 5, 10])
    ax.set_title("Predicted minus reference luminance", loc="left", fontsize=14, pad=12)
    figure.colorbar(image, ax=ax, shrink=.84, label="Luminance difference (cd/m²)")
    figure.supxlabel("1 mm tiles   ·   Gray indicates excluded area", fontsize=10, color="#48566c")
    figure.savefig(path, format="png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path, help="带 X、Z 坐标的正视亮度 CSV")
    parser.add_argument("--prediction", type=Path, required=True, help="仿真结果 NPZ")
    parser.add_argument("--out", type=Path, help="输出文件前缀，默认在预测文件同目录生成 compare_模型名")
    args = parser.parse_args(argv)
    prefix = args.out or args.prediction.with_name("compare_" + args.prediction.stem)
    report, png = Path(str(prefix) + ".json"), Path(str(prefix) + ".png")
    try:
        if report.resolve() == args.prediction.with_suffix(".json").resolve():
            raise ValueError("请更换输出前缀，避免覆盖仿真参数 JSON")
        summary, residual = compare(args.reference, args.prediction)
        text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        report.parent.mkdir(parents=True, exist_ok=True)
        _plot(residual, png)
        report.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(f"{exc}\n{UNITS}")
    for note in summary["notes"]:
        print(note)
    print(f"有效面元 {summary['retained_tiles']}，MAE {summary['errors']['mae_cd_m2']:.5g} cd/m²，"
          f"RMSE {summary['errors']['rmse_cd_m2']:.5g} cd/m²")
    print(report, png, sep="\n")


if __name__ == "__main__":
    main()
