"""RGB 光源装配与光度采样。所有光源独立，角度单位 °，位置 mm，通量 lm。"""
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
KEYS = ("source", "mcd", "rotation", "led_size", "exponent", "enabled", "tilt",
        "azimuth", "source_mode", "angle_csv", "ray_csv", "ray_flux_lm", "die_layout",
        "angle_policy", "angle_flux_lm", "source_medium")
MODES = ("cosine", "angular", "rays")
ANGLE_POLICIES = ("strict", "zero", "hold")
QUANTILES = 65537


def _frame(axis):
    if axis not in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"):
        raise ValueError("接收轴须为 ±X、±Y 或 ±Z")
    idx = "XYZ".index(axis[1])
    basis = np.eye(3)
    return basis[idx] * (1 if axis[0] == "+" else -1), *np.delete(basis, idx, axis=0)


def source_basis(axis, tilt=0., azimuth=0.):
    """在原接收坐标基上进行最短倾转。保持原方向与旧版芯片坐标一致。"""
    normal, h, v = _frame(axis)
    if tilt == 0.:
        return normal, h, v
    alpha, beta = math.radians(tilt), math.radians(azimuth)
    co, si = math.cos(beta), math.sin(beta)
    radial = h*co + v*si
    n = normal*math.cos(alpha) + radial*math.sin(alpha)
    shift = radial*(math.cos(alpha) - 1.) - normal*math.sin(alpha)
    return n, h + co*shift, v + si*shift


def emitter_list(cfg):
    """返回可独立编辑的各灯副本。第一颗只提取光源字段。"""
    return [deepcopy({k: cfg[k] for k in KEYS if k in cfg})] + deepcopy(cfg.get("extra_sources", []))


def array_copies(lamp, axis, columns, rows, pitch_x, pitch_y, centered=False):
    """在接收面横纵轴阵列，第一颗作为定位点，返回含原灯的完整阵列。"""
    _, h, v = _frame(axis)
    if min(rows, columns) < 1 or (rows > 1 and not pitch_y) or (columns > 1 and not pitch_x):
        raise ValueError("阵列行列数应为正，多行或多列时对应间距不能为零")
    origin = np.array(lamp["source"], dtype=float)
    if centered:
        origin -= .5*((columns-1)*pitch_x*h + (rows-1)*pitch_y*v)
    return [dict(deepcopy(lamp), source=(origin + i*pitch_x*h + j*pitch_y*v).tolist())
            for j in range(rows) for i in range(columns)]


def _table(path, columns):
    """UTF-8 的逗号、分号、制表符或空白分隔数字表，可有一行标题。"""
    with path.open("r", encoding="utf-8-sig") as stream:
        first = next((s for row in stream if (s := row.partition("#")[0].strip())), None)
        if not first:
            raise ValueError("文件没有数据")
        sep = "," if "," in first else ";" if ";" in first else None
        tokens = first.split(sep)
        if len(tokens) != columns:
            raise ValueError(f"需要 {columns} 列，当前首行有 {len(tokens)} 列")
        try:
            float(tokens[0])
        except ValueError:
            if not any(ch.isalpha() for ch in tokens[0]):
                raise ValueError("首列缺少数值或列名") from None
        else:
            stream.seek(0)
        try:
            values = np.loadtxt(stream, delimiter=sep, dtype=np.float64, ndmin=2)
        except ValueError as exc:
            raise ValueError(f"数值表格式错误，要求每行 {columns} 列。{exc}") from exc
    if not len(values) or values.shape[1] != columns or not np.isfinite(values).all():
        raise ValueError(f"需要非空的 {columns} 列有限数值表")
    return values


def _ies(path):
    """仅接受旋转对称、无倾斜校正的 LM-63 Type C，相对强度归一化。"""
    rows = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    start = next((i for i, r in enumerate(rows) if r.strip().upper().startswith("TILT=")), None)
    if start is None or rows[start].strip().upper() != "TILT=NONE":
        raise ValueError("IES 需要 TILT=NONE")
    try:
        data = np.array(" ".join(rows[start+1:]).replace(",", " ").split(), dtype=float)
    except ValueError:
        raise ValueError("IES 数字表格式错误") from None
    if len(data) < 18 or not np.isfinite(data).all():
        raise ValueError("IES 数据不完整")
    n = int(data[3])
    if n < 2 or n != data[3] or data[4] != 1 or data[5] != 1:
        raise ValueError("仅支持 Type C、单个水平角的轴对称 IES")
    if len(data) != 14 + 2*n or data[13+n] != 0 or data[2] <= 0:
        raise ValueError("IES 角度表、光强表长度或倍率无效")
    theta, intensity = data[13:13+n], data[14+n:] * data[2]
    return np.column_stack((theta, intensity))


def _angular_table(table, policy="strict", ies=False):
    """Use the measured interval itself for a hard cutoff. No ramp across an unmeasured cone."""
    if policy not in ANGLE_POLICIES:
        raise ValueError("缺角处理须为 strict、zero 或 hold")
    theta, intensity = table.T
    if (len(theta) < 2 or not np.isfinite(table).all() or np.any(np.diff(theta) <= 0)
            or theta[0] < 0 or theta[-1] > 180 or np.any(intensity < 0)):
        raise ValueError("至少两行，角度须在 0° 至 180° 内严格递增，光强非负且有限")
    if theta[0] >= 90:
        raise ValueError("原始曲线与前半球没有有效重叠")
    # Preserve earlier Type C support for LM-63 files with an explicit all-zero rear.
    zero_back = ies and np.any(theta == 90) and not np.any(intensity[theta > 90])
    if policy == "strict" and (theta[0] != 0 or (theta[-1] != 90 and not zero_back)):
        raise ValueError(f"原表 {theta[0]:.7g}° 至 {theta[-1]:.7g}°。严格模式要求 0° 至 90°，"
                         "请检查数据或选择缺角处理方式")
    lo, hi = (theta[0], min(90., theta[-1])) if policy == "zero" else (0., 90.)
    support = np.r_[lo, theta[(theta > lo) & (theta < hi)], hi]
    values = np.interp(support, theta, intensity)
    if not values.max() > 0:
        raise ValueError("前半球没有非零光强")
    axial = float(values[0]) if lo == 0 else 0.
    scale = axial or float(values.max())
    # 在原角度域作分段线性插值，对 u=cosθ 积分。保留原始节点以解析窄峰。
    degrees = np.union1d(support, np.linspace(lo, hi, 18001))[::-1]
    density = np.interp(degrees, support, values/scale)
    u = np.cos(np.deg2rad(degrees))
    if hi == 90:
        u[0] = 0.
    if lo == 0:
        u[-1] = 1.
    cdf = np.r_[0., np.cumsum(.5 * (density[:-1] + density[1:]) * np.diff(u))]
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
        raise ValueError("配光积分无效，请检查角度和强度")
    quantile = np.interp(np.linspace(0., cdf[-1], QUANTILES), cdf, u)
    quantile.flags.writeable = False
    info = dict(start_deg=float(theta[0]), end_deg=float(theta[-1]), samples=len(theta),
                above_90=int((theta > 90).sum()), start_used_deg=float(lo), end_used_deg=float(hi),
                value_0=axial, value_90=float(values[-1]) if hi == 90 else 0.,
                interpolated_90=bool(theta[-1] > 90 and not np.any(theta == 90)),
                policy=policy, lm_per_mcd=float(.002*math.pi*cdf[-1]) if axial else None,
                peak_solid_angle_sr=float(2*math.pi*cdf[-1]*(scale/values.max())))
    return info, quantile


def _distribution(table):
    """Compatibility helper for the original, complete 0–90° distributions."""
    info, quantile = _angular_table(table)
    if info["lm_per_mcd"] is None:
        raise ValueError("轴向光强定标要求 0° 光强大于零")
    return info["lm_per_mcd"], quantile


@lru_cache(maxsize=8)
def _read(path, mode, stamp, size, policy="strict"):
    if mode == "angular":
        ies = path.suffix.lower() == ".ies"
        return _angular_table(_ies(path) if ies else _table(path, 2), policy, ies)
    data = _table(path, 7)
    weights = data[:, 6]
    if (weights < 0).any() or not (weights > 0).any():
        raise ValueError("光线权重不能为负，且至少一条权重大于零")
    data = data[weights > 0]
    norm = np.linalg.norm(data[:, 3:6], axis=1)
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise ValueError("光线方向不能为零或超出范围")
    data[:, 3:6] /= norm[:, None]
    cdf = np.cumsum(data[:, 6] / data[:, 6].max())
    data[:, 6] = cdf / cdf[-1]
    data[-1, 6] = 1.
    data.flags.writeable = False
    return data


def _data(lamp):
    mode = lamp["source_mode"]
    key = "angle_csv" if mode == "angular" else "ray_csv"
    name = lamp.get(key)
    if not isinstance(name, (str, Path)) or not str(name).strip():
        raise ValueError("请选择配光文件" if mode == "angular" else "请选择光线文件")
    path = ROOT / Path(name)
    try:
        stat = path.stat()
        policy = lamp.get("angle_policy", "strict") if mode == "angular" else "strict"
        if policy not in ANGLE_POLICIES:
            raise ValueError("未知的配光缺角处理方式")
        return _read(path, mode, stat.st_mtime_ns, stat.st_size, policy)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"{path.name} 读取失败，{exc}") from exc


def angular_info(lamp):
    """原表范围、90°插值及积分信息。无需修改光源或启动 GPU。"""
    return dict(_data(dict(lamp, source_mode="angular"))[0])


def _numbers(value, name):
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} 须为三个有限数值")
    return a.astype(float)


def _power(lamp):
    """光线文件定义空间和方向概率，绝对通量单独输入，三个 mcd 用作分色比例。"""
    if not isinstance(lamp, dict):
        raise ValueError("光源配置应为字典")
    if type(lamp.get("enabled", True)) is not bool:
        raise ValueError("enabled 必须为布尔值")
    mode = lamp.get("source_mode", "cosine")
    if mode not in MODES:
        raise ValueError("未知光源类型")
    if "die_layout" in lamp:
        # Each RGB row gives local centre (x, y) and full width, height
        # normalized to the package side, before in-plane rotation.
        layout = np.asarray(lamp["die_layout"])
        if (layout.shape != (3, 4) or layout.dtype.kind not in "fiu" or
                not np.isfinite(layout).all() or np.any(layout[:, 2:] <= 0) or
                np.any(np.abs(layout[:, :2].astype(float)) + layout[:, 2:] * .5 > .500001)):
            raise ValueError("灯芯布局需按 RGB 提供封装内的归一化中心和正宽高，共 3 行 4 列")
    _numbers(lamp.get("source"), "光源中心")
    intensities = _numbers(lamp.get("mcd"), "RGB 轴向光强或比例")
    if intensities.min() < 0:
        raise ValueError("RGB 光强或比例不能为负")
    for key, default, lo, hi in (("tilt", 0., 0., 180.), ("azimuth", 0., -math.inf, math.inf),
                                  ("rotation", 0., -math.inf, math.inf), ("led_size", 1., 0., math.inf),
                                  ("exponent", 1., .01, 100.)):
        x = lamp.get(key, default)
        if type(x) not in (float, int) or not math.isfinite(x) or not lo <= x <= hi:
            raise ValueError(f"光源参数 {key} 超出范围")
    if not lamp.get("enabled", True) or not intensities.any():
        return np.zeros(3), None
    dataset = None
    if mode == "angular":
        info, dataset = _data(lamp)
        total = lamp.get("angle_flux_lm")
        if total is not None:
            if type(total) not in (float, int) or not math.isfinite(total) or total <= 0:
                raise ValueError("前半球总通量 angle_flux_lm 必须是正数（lm）")
            weights = intensities/intensities.max()
            flux = weights / weights.sum() * total
        else:
            if info["lm_per_mcd"] is None:
                raise ValueError("0° 处无光，不能用轴向光强定标，请改用前半球总通量（lm）")
            flux = intensities * info["lm_per_mcd"]
    elif mode == "rays":
        total = lamp.get("ray_flux_lm")
        if type(total) not in (float, int) or not math.isfinite(total) or total <= 0:
            raise ValueError("光线模式须指定大于零的光通量 ray_flux_lm（lm）")
        dataset = _data(lamp)
        flux = intensities / intensities.sum() * total
    else:
        flux = intensities * (.002 * math.pi / (1. + lamp.get("exponent", 1.)))
    if not np.isfinite(flux.sum()) or not flux.any():
        raise ValueError("光通量计算超出范围")
    return flux, dataset


def _lamps(cfg):
    _frame(cfg["axis"])
    extra = cfg.get("extra_sources", [])
    if not isinstance(extra, list):
        raise ValueError("extra_sources 须为数组")
    for i, lamp in enumerate([cfg, *extra]):
        try:
            medium = lamp.get("source_medium", -1) if isinstance(lamp, dict) else -1
            if type(medium) is not int or medium < -1:
                raise ValueError("起始介质须为 -1（空气）或从 0 开始的透明零件序号")
            if medium >= 0 and "materials" in cfg:
                materials = cfg["materials"]
                if medium >= len(materials) or materials[medium].get("kind") != "glass":
                    raise ValueError(f"起始介质 {medium} 未对应有效的透明零件，请重新选择")
            flux, dataset = _power(lamp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"LED {i+1}，{exc}") from exc
        if flux.any():
            yield i, lamp, flux, dataset


def summary(cfg):
    """返回总发光通量 lm 和点亮的灯芯数量。编辑时允许全灭。"""
    total, count = 0., 0
    for _, _, flux, _ in _lamps(cfg):
        total += float(flux.sum())
        count += int(np.count_nonzero(flux))
    if not math.isfinite(total):
        raise ValueError("光源总通量超出范围")
    return total, count


def validate_sources(cfg):
    if not summary(cfg)[1]:
        raise ValueError("至少需启用一颗 LED 并点亮一个通道")


def prepare_sources(cfg, dies):
    """每个点亮的灯芯对应一项。光线表第七列为累计概率，最后一项恒为 1。"""
    output = []
    for i, lamp, flux, dataset in _lamps(cfg):
        axis, h, v = source_basis(cfg["axis"], lamp.get("tilt", 0.), lamp.get("azimuth", 0.))
        size = float(lamp.get("led_size", 1.))
        twist = math.radians(lamp.get("rotation", 0.))
        co, si = math.cos(twist), math.sin(twist)
        root = np.array(lamp["source"], dtype=float)
        rays = np.empty((0, 7), dtype=np.float64)
        angular = np.empty(0, dtype=np.float64)
        mode = lamp.get("source_mode", "cosine")
        if mode == "rays":
            # 光线数据相对于整灯中心，已含真实发光位置，不能再次套用估计芯片尺寸和偏移。
            transform = np.stack((co*h + si*v, -si*h + co*v, axis))
            rays = np.empty_like(dataset, order="C")
            rays[:, :3] = dataset[:, :3] @ transform + root
            rays[:, 3:6] = dataset[:, 3:6] @ transform
            rays[:, 6] = dataset[:, 6]
            rays.flags.writeable = False
            size = 0.
        elif mode == "angular":
            angular = dataset
        for ch, power in enumerate(flux):
            if power <= 0:
                continue
            if "die_layout" in lamp:
                x, y, w, t = lamp["die_layout"][ch]
            else:
                x, y = dies[ch]["estimated_center_mm"]
                w, t = dies[ch]["estimated_size_mm"]
            origin = root + size*((x*co - y*si)*h + (x*si + y*co)*v)
            output.append(dict(channel=ch, flux=float(power), index=i, medium=lamp.get("source_medium", -1),
                               origin=origin, horizontal=h, vertical=v, axis=axis,
                               half_x=w*size/2, half_y=t*size/2, twist=twist,
                               exponent=lamp.get("exponent", 1.), angular=angular, rays=rays))
    return output
