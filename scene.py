"""场景参数与三角网格。长度单位 mm，光通量单位 lm，光源中心位于原点。"""
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
import math
import os
from pathlib import Path
import struct

import numpy as np


DEFAULTS = {
    "mode": "reflector", "flux": 100.0, "source_radius": 1.0, "angle": 90.0,
    "height": 100.0, "width": 200.0, "pixels": 151, "rays": 1_000_000,
    "seed": 42, "max_bounces": 12, "z0": 5.0, "length": 35.0, "r0": 8.0,
    "r1": 25.0, "reflectivity": 0.92, "ior": 1.49, "absorption": 0.001,
    "stl_path": "", "backend": "auto",
}
SEGMENTS = 128
MAX_TRIANGLES = 1_000_000
_INTEGER_RANGES = {
    "pixels": (3, 2048), "rays": (1, 100_000_000),
    "seed": (0, 2**31 - 1), "max_bounces": (0, 64),
}
_CHOICES = {"mode": ("free", "reflector", "glass", "stl"),
            "backend": ("auto", "optix", "cuda", "cpu")}
_F32 = np.finfo(np.float32)


def validate(cfg=None):
    """将部分参数或界面中的文本值规范化，返回独立副本。STL 内容在建网时校验。"""
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, Mapping):
        raise ValueError("场景配置必须是字典")
    for key in cfg:
        if key not in DEFAULTS:
            raise ValueError(f"未知场景参数 {key!r}")
    c = {**DEFAULTS, **cfg}
    for key, options in _CHOICES.items():
        value = c[key]
        if not isinstance(value, str) or value.strip().lower() not in options:
            raise ValueError(f"{key} 只能为 {'、'.join(options)}")
        c[key] = value.strip().lower()
    for key, (lo, hi) in _INTEGER_RANGES.items():
        try:
            number = Decimal(str(c[key]).strip())
        except (ValueError, InvalidOperation):
            raise ValueError(f"{key} 必须为整数") from None
        if not number.is_finite() or not lo <= number <= hi or number != int(number):
            raise ValueError(f"{key} 必须为 {lo} 到 {hi} 之间的整数")
        c[key] = int(number)
    for key, default in DEFAULTS.items():
        if not isinstance(default, float):
            continue
        try:
            if isinstance(c[key], (bool, np.bool_)):
                raise ValueError
            x = float(c[key])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{key} 必须是数值") from None
        if not math.isfinite(x) or abs(x) > _F32.max or 0 < abs(x) < _F32.tiny:
            raise ValueError(f"{key} 必须是单精度范围内的有限数值")
        c[key] = x
    for key in ("flux", "height", "width", "z0", "length", "r0", "r1"):
        if c[key] <= 0:
            raise ValueError(f"{key} 必须大于 0")
    for key in ("source_radius", "absorption"):
        if c[key] < 0:
            raise ValueError(f"{key} 不能为负")
    if not 0 < c["angle"] <= 90:
        raise ValueError("发射半角 angle 必须大于 0° 且不超过 90°")
    if not 0 <= c["reflectivity"] <= 1:
        raise ValueError("反射率 reflectivity 必须在 0 到 1 之间")
    if c["ior"] < 1:
        raise ValueError("折射率 ior 必须大于等于 1")
    if c["mode"] in ("reflector", "glass"):
        top = c["z0"] + c["length"]
        if top >= c["height"] or not np.float32(c["z0"]) < np.float32(top) < np.float32(c["height"]):
            raise ValueError("元件位置须满足 0 < z0 < z0 + length < height，且各面不能在单精度下重合")
    if not isinstance(c["stl_path"], (str, os.PathLike)):
        raise ValueError("stl_path 必须是文件路径")
    c["stl_path"] = str(c["stl_path"]).strip()
    if c["mode"] == "stl" and not c["stl_path"]:
        raise ValueError("请选择 STL 文件")
    return c


def _round_mesh(c):
    """侧壁按从 +Z 观察的逆时针方向连接，玻璃上下端面分别朝 +Z、-Z。"""
    phi = np.arange(SEGMENTS) * (2 * np.pi / SEGMENTS)
    xy = np.column_stack((np.cos(phi), np.sin(phi)))
    closed = c["mode"] == "glass"
    z0, z1 = c["z0"], c["z0"] + c["length"]
    a = np.column_stack((xy * c["r0"], np.full(SEGMENTS, z0)))
    b = np.column_stack((xy * (c["r0"] if closed else c["r1"]), np.full(SEGMENTS, z1)))
    a_next, b_next = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    faces = [np.stack((a, a_next, b_next), axis=1), np.stack((a, b_next, b), axis=1)]
    if closed:
        bottom = np.tile([0, 0, z0], (SEGMENTS, 1))
        top = np.tile([0, 0, z1], (SEGMENTS, 1))
        faces.extend([np.stack((bottom, a_next, a), axis=1), np.stack((top, b, b_next), axis=1)])
    return np.ascontiguousarray(np.concatenate(faces), dtype=np.float32)


# 二进制 STL 的每条记录为 12 个小端浮点数和 2 字节属性。法线由顶点重新计算。
_FACET = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def _ascii_stl(stream):
    """逐面校验 ASCII STL，可含多个 solid。分批转换，避免为百万片保留 Python 对象。"""
    lines = (line.strip().lower().split() for line in stream if line.strip())
    chunks, batch = [], []
    count = 0

    def vector(words, prefix):
        if len(words) != len(prefix) + 3 or words[:-3] != prefix:
            raise ValueError("ASCII STL 法线或顶点格式错误")
        try:
            coords = tuple(map(float, words[-3:]))
        except (ValueError, OverflowError):
            raise ValueError("ASCII STL 含非法坐标") from None
        if not all(math.isfinite(x) and abs(x) <= _F32.max for x in coords):
            raise ValueError("ASCII STL 含非有限或超出单精度范围的坐标")
        return coords

    for start in lines:
        if start[0].removeprefix(b"\xef\xbb\xbf") != b"solid":
            raise ValueError("ASCII STL 缺少 solid")
        for fields in lines:
            if fields[0] == b"endsolid":
                break
            count += 1
            if count > MAX_TRIANGLES:
                raise ValueError(f"STL 三角形不能超过 {MAX_TRIANGLES} 片")
            vector(fields, [b"facet", b"normal"])
            if next(lines, None) != [b"outer", b"loop"]:
                raise ValueError("ASCII STL 缺少 outer loop")
            batch.append([vector(next(lines, []), [b"vertex"]) for _ in range(3)])
            if next(lines, None) != [b"endloop"] or next(lines, None) != [b"endfacet"]:
                raise ValueError("ASCII STL 三角形缺少 endloop 或 endfacet")
            if len(batch) >= 8192:
                chunks.append(np.array(batch, dtype=np.float32))
                batch.clear()
        else:
            raise ValueError("ASCII STL 缺少 endsolid")
    if batch:
        chunks.append(np.array(batch, dtype=np.float32))
    if not chunks:
        raise ValueError("STL 中没有三角形")
    return np.concatenate(chunks)


def _read_stl(path, height):
    try:
        with Path(path).open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            header = stream.read(84)
            n = struct.unpack_from("<I", header, 80)[0] if len(header) == 84 else None
            # 二进制头也可能以 solid 开头，因此优先核对面数与文件长度。
            if n is not None and size == 84 + 50 * n:
                if not 1 <= n <= MAX_TRIANGLES:
                    raise ValueError(f"STL 三角形数量应为 1 到 {MAX_TRIANGLES} 片")
                records = np.fromfile(stream, dtype=_FACET, count=n)
                if len(records) != n or not np.isfinite(records["normal"]).all():
                    raise ValueError("二进制 STL 文件不完整或法线无效")
                mesh = records["vertices"]
            else:
                if b"\0" in header:
                    raise ValueError("二进制 STL 文件长度与三角形数量不符")
                stream.seek(0)
                mesh = _ascii_stl(stream)
    except OSError as exc:
        raise ValueError(f"无法读取 STL 文件 {path}，{exc}") from exc
    if not np.isfinite(mesh).all():
        raise ValueError("STL 顶点必须是有限数值")
    # 分块以双精度判断共线，避免单精度叉积下溢导致有效小三角形被丢弃。
    keep = np.empty(len(mesh), dtype=bool)
    for i in range(0, len(mesh), 65536):
        chunk = mesh[i:i + 65536].astype(np.float64)
        edges = chunk[:, 1:] - chunk[:, :1]
        keep[i:i + len(chunk)] = np.any(np.cross(edges[:, 0], edges[:, 1]) != 0, axis=1)
    if not keep.any():
        raise ValueError("STL 中没有有效三角形，所有面片都已退化")
    mesh = mesh[keep]
    if mesh[:, :, 2].min() <= 0 or mesh[:, :, 2].max() >= np.float32(height):
        raise ValueError("STL 所有有效顶点须位于光源与接收面之间（0 < z < height，单位 mm）")
    return np.ascontiguousarray(mesh, dtype=np.float32)


def build_mesh(cfg=None):
    """仅生成光学元件，返回连续 float32 数组，形状为 (三角形数, 3, 3)。"""
    c = validate(cfg)
    if c["mode"] == "free":
        return np.empty((0, 3, 3), dtype=np.float32)
    if c["mode"] == "stl":
        return _read_stl(c["stl_path"], c["height"])
    return _round_mesh(c)
