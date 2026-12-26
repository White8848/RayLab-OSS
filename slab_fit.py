"""用正入射平板透过率和 2.5° 外通量占比拟合均匀介质，非标准雾度仪模型。"""
from copy import deepcopy
import csv
import math
from pathlib import Path

import numpy as np


def _plate():
    # 使用几何相似性。将厚度缩放到 1 mm，所有系数同时乘实际厚度。
    points = np.array([[-96, -96, 1], [96, -96, 1], [96, 96, 1], [-96, 96, 1],
                       [-96, -96, 2], [96, -96, 2], [96, 96, 2], [-96, 96, 2]], np.float32)
    sides = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                      [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    mesh = points[sides[:, [0, 1, 2, 0, 2, 3]]].reshape(-1, 3, 3)
    return dict(name="slab", mesh=mesh, bbox=np.array([points.min(0), points.max(0)]), volume=192.**2)


_PLATE = _plate()
# 将起点略微移离平板三角形的共边。单行射线表固定入射方向，不采样发散角。
_BEAM = dict(index=0, channel=0, flux=1., axis=[0., 0., 1.], horizontal=[1., 0., 0.],
             vertical=[0., 1., 0.], origin=[0., 0., 0.], half_x=0., half_y=0., twist=0.,
             exponent=1., angular=np.empty(0, np.float64),
             rays=np.array([[.013, .007, 0., 0., 0., 1., 1.]], np.float64))


class FitCancelled(Exception):
    pass


def validate_measurements(rows):
    """行格式为厚度 mm、透射率 0…1、离轴比例 0…1。相同厚度的重复测量等权。"""
    try:
        data = np.asarray(rows, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("请填写有效的平板测量数据") from exc
    if data.ndim != 2 or data.shape[1] != 3 or not len(data):
        raise ValueError("至少输入一个样片的厚度、透射率和离轴比例")
    for i, (d, t, h) in enumerate(data, 1):
        if not np.isfinite([d, t, h]).all() or not (d > 0 and 0 < t <= 1 and 0 <= h <= 1):
            raise ValueError(f"第 {i} 行无效。厚度须为正，透射率在 (0, 100%]，离轴比例在 [0, 100%]")
    return data


def read_measurements(path):
    """CSV 中两项光学量均为百分数。返回内部使用的 0…1 比例。"""
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.reader(stream), 1):
            if not row or row[0].strip().startswith("#"):
                continue
            if len(row) != 3:
                raise ValueError(f"CSV 第 {i} 行需要三列")
            if not rows and ("厚度" in row[0] or "thick" in row[0].lower()):
                continue
            try:
                rows.append([float(row[0]), float(row[1].strip().rstrip("%"))/100.,
                             float(row[2].strip().rstrip("%"))/100.])
            except ValueError:
                raise ValueError(f"CSV 第 {i} 行包含非法数值") from None
    return validate_measurements(rows)


def predict(thickness, mu_s, mu_a, *, ior=1.52, g=.75, rays=65536, seed=419, depth=512):
    """μs 为样片的实际散射系数，μa 为吸收系数，均为 mm⁻¹。所有输出为通量比例。"""
    if not (np.isfinite([thickness, mu_s, mu_a, ior, g]).all() and thickness > 0 and
            mu_s >= 0 and mu_a >= 0 and 1 <= ior <= 10 and -.999 <= g <= .999):
        raise ValueError("平板厚度须为正，系数须非负，折射率 1–10，g 在 ±0.999 以内")
    if not (type(rays) is int and 1 <= rays <= 100_000_000 and type(depth) is int and
            1 <= depth <= 1024 and type(seed) is int and 0 <= seed <= 2**32-1):
        raise ValueError("平板追迹光线数、种子或交互上限无效")
    import assembly_gpu
    mat = dict(kind="glass", ior=float(ior), g=float(g), mu_a=float(mu_a*thickness),
               mu_s=float(mu_s*thickness), loading=3., rho=0., specular=0., name="slab")
    cfg = dict(axis="+Z", detector=[0., 0., 2.001], width=192., angle=2.5, led_size=0.,
               rotation=0., pixels=5, max_bounces=depth, cutoff=1e-10, seed=seed,
               rays=rays, materials=[mat])
    maps, sums, lost, _, _, backend, _, _ = assembly_gpu.run(cfg, [_PLATE], (), prepared=[_BEAM])
    ratios = sums[0] / rays
    if (not np.isfinite(ratios).all() or not np.isclose(ratios[:4].sum(), 1., rtol=1e-8) or
            not np.allclose(maps[0].sum(axis=(1, 2)), sums[0, [0, 4]], rtol=1e-8, atol=1e-8) or
            not np.isclose(lost.sum(), sums[0, 2], rtol=1e-8, atol=1e-8)):
        raise ArithmeticError("平板追迹未通过光通量校验")
    through, cone = float(ratios[0]), float(ratios[4])
    return dict(transmission=through, off_axis=max(0., 1.-cone/through) if through else None,
                escaped=float(ratios[1]), absorbed=float(ratios[2]), truncated=float(ratios[3]),
                boundary=float(ratios[9]), cone_flux=cone, backend=backend)


def fit_slab(rows, *, ior=1.52, g=.75, loading=3., rays=65536, seed=419,
             progress=None, cancelled=None):
    """以两项光学量的绝对残差等权拟合。内层用共同随机数，最终使用新种子复核。"""
    data = validate_measurements(rows)
    if not (1 <= ior <= 10 and -.999 <= g <= .999 and 0 < loading <= 1000):
        raise ValueError("折射率、各向异性或样片添加量无效，添加量须大于 0‰")
    if type(rays) is not int or not 1024 <= rays <= 1_000_000:
        raise ValueError("复核光线数须在 1024 至 100 万之间")
    d, t, h = data.T
    scale = float(np.median(d))
    # 未散射的正向分量给出初始消光深度估计，后续全部使用 OptiX 的实际多次散射。
    r = ((ior-1)/(ior+1))**2
    clear = (1-r)/(1+r)
    tau = np.maximum(0., -np.log(np.maximum(t*(1-h)/clear, 1e-6)))
    scatter = np.minimum(tau, -np.log(np.maximum(1.-h, 1e-6)))
    guess = np.median(np.array([scatter, tau-scatter])/d, axis=1)
    # 在 log(1 + μ × 中位厚度) 空间迭代，允许散射或吸收精确达到零。
    bound = np.log1p(scale*np.array([1e5*loading/3., 1e5]))
    x = np.clip(np.log1p(guess * scale), 0, bound)
    calls = 0

    def evaluate(z, n, independent=False):
        nonlocal calls
        coeff = np.expm1(z) / scale
        output = []
        for j, thickness in enumerate(d):
            if cancelled and cancelled():
                raise FitCancelled()
            trial_seed = (seed + (0x6142A7BD if independent else 0) + 65537*j) & 0xffffffff
            output.append(predict(float(thickness), *coeff, ior=ior, g=g, rays=n, seed=trial_seed,
                                  depth=1024 if independent else 512))
            calls += 1
        pred = np.array([[p["transmission"], p["off_axis"] if p["off_axis"] is not None else -1.]
                         for p in output])
        residual = (pred - data[:, 1:]).ravel()
        return residual, output

    # 对两个系数使用带边界的阻尼高斯-牛顿迭代。候选步不改进时回溯缩短。
    phases = ((min(rays, 8192), 5, .08), (min(rays, 49152), 4, .025))
    for phase, (n, iterations, step) in enumerate(phases):
        residual, _ = evaluate(x, n)
        for k in range(iterations):
            if progress:
                progress(phase*5+k, f"第 {phase+1} 阶段   ·   每片 {n:,} 条   ·   "
                         f"当前 RMSE {100*np.sqrt(np.mean(residual**2)):.3f} 个百分点")
            jac = []
            for j in (0, 1):
                shifted = x.copy()
                shifted[j] = min(bound[j], x[j]+step)
                if shifted[j] == x[j]:
                    shifted[j] = max(0., x[j]-step)
                diff, _ = evaluate(shifted, n)
                jac.append((diff-residual)/(shifted[j]-x[j]))
            J = np.column_stack(jac)
            norm = J.T @ J
            delta = np.linalg.solve(norm + np.eye(2)*1e-5, -J.T @ residual)
            for j in (0, 1):
                if x[j] + delta[j] < 0:
                    delta[j] = -x[j]
                    col = J[:, 1-j]
                    delta[1-j] = -(col @ (residual + J[:, j]*delta[j]))/(col @ col+1e-5)
            delta /= max(1., np.linalg.norm(delta))
            accepted = False
            for factor in (1., .5, .2):
                candidate = np.clip(x + factor*delta, 0., bound)
                if np.max(abs(candidate-x)) < .00015:
                    break
                trial, _ = evaluate(candidate, n)
                if trial@trial < residual@residual:
                    x, residual, accepted = candidate, trial, True
                    break
            if not accepted:
                break
    if progress:
        progress(9, f"更换随机种子复核   ·   每片 {rays:,} 条")
    err, fitted = evaluate(x, rays, independent=True)
    if any(p["off_axis"] is None for p in fitted):
        raise ValueError("复核时未接收到透射光，无法确定离轴比例。请核对数据或增加光线数。")
    effective, absorption = np.expm1(x) / scale
    rmse = float(np.sqrt(np.mean(err**2)))
    warnings = []
    if len(set(d)) == 1:
        warnings.append("仅有一种厚度，建议用另一厚度独立检验")
    if np.any(h > .99) or np.any(t < .01):
        warnings.append("观测接近饱和或透光过低，参数可能难以区分")
    if rmse > .02:
        warnings.append("复核误差超过 2 个百分点，请核对测量条件或模型")
    untraced = max(p["truncated"] for p in fitted)
    if untraced > .001:
        warnings.append(f"未解算通量最高 {untraced:.2%}，不建议直接用于预测")
    return dict(mu_s=min(1e5, float(effective*3./loading)), mu_s_effective=float(effective),
                mu_a=min(1e5, float(absorption)), ior=float(ior), g=float(g),
                loading=float(loading), predictions=fitted, rmse=rmse,
                calls=calls, warnings=warnings, max_unresolved=untraced)


def apply_fit(material, fit):
    """保留工程当前添加量、表面配置和分色覆盖。"""
    if material.get("kind") != "glass":
        raise ValueError("仅能对透光介质应用平板拟合")
    return dict(deepcopy(material), **{k: float(fit[k]) for k in ("ior", "g", "mu_s", "mu_a")})
