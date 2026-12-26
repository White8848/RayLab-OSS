"""Open CASCADE STEP 装配读取与封闭网格缓存。世界坐标为 mm，体积为 mm³。

仅从 STEP 建网时需要 vendor/cad 中的 cadquery-ocp-novtk 8；读取 npz 只需要 NumPy。
"""
from io import BytesIO
import math
from pathlib import Path
import sys

import numpy as np


_VENDOR = Path(__file__).resolve().parent / "vendor" / "cad"


def _instances(path):
    """按装配顺序展开实例，逐级累乘放置变换，不将同一产品的多个实例合并。"""
    if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label
    from OCP.TDataStd import TDataStd_Name
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.collections import Sequence_TDF_Label
    from OCP.IFSelect import IFSelect_RetDone

    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    # Python 负责打开路径，避免 Windows 代码页限制。输入为自包含的 STEP 装配。
    with BytesIO(Path(path).read_bytes()) as stream:
        if reader.ReadStream("assembly.step", stream) != IFSelect_RetDone or not reader.Transfer(doc):
            raise ValueError(f"无法解析 STEP 文件 {path}")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def visit(label, location):
        if tool.IsReference_s(label):
            location = location.Multiplied(tool.GetLocation_s(label))
            product = TDF_Label()
            if not tool.GetReferredShape_s(label, product):
                raise ValueError("STEP 装配包含无法解析的零件引用")
            label = product
        if tool.IsAssembly_s(label):
            children = Sequence_TDF_Label()
            tool.GetComponents_s(label, children)
            for k in range(1, children.Length() + 1):
                yield from visit(children.Value(k), location)
            return
        attr = TDataStd_Name()
        name = attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else ""
        shape = tool.GetShape_s(label).Moved(location)
        it = TopExp_Explorer(shape, TopAbs_SOLID)
        while it.More():
            yield name or "Solid", it.Current()
            it.Next()

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        yield from visit(roots.Value(i), TopLoc_Location())


def _triangulate(solid, deflection, angle, *, with_faces=False):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    # 遇到面片缺失时重新划分整个实体，以保证同一条边两侧的取样一致。
    for scale in (1.0, 0.24, 0.06):
        BRepTools.Clean_s(solid)
        mesher = BRepMesh_IncrementalMesh(solid, deflection * scale, False,
                                                angle if scale == 1 else min(angle, 0.14), True)
        if not mesher.IsDone():
            continue
        it = TopExp_Explorer(solid, TopAbs_FACE)
        blocks = []
        while it.More():
            face = TopoDS.Face(it.Current())
            location = TopLoc_Location()
            poly = BRep_Tool.Triangulation_s(face, location)
            if poly is None or poly.NbTriangles() == 0:
                break
            transform = location.Transformation()
            nodes = np.array([poly.Node(i).Transformed(transform).Coord()
                              for i in range(1, poly.NbNodes() + 1)], dtype=np.float32)
            faces = np.array([poly.Triangle(i).Get() for i in range(1, poly.NbTriangles() + 1)]) - 1
            if (face.Orientation() == TopAbs_REVERSED) != transform.IsNegative():
                faces = faces[:, ::-1]
            blocks.append(nodes[faces])
            it.Next()
        else:
            if blocks:
                raw = np.concatenate(blocks)
                if with_faces:
                    # Local zero-based TopoDS_Face ordinals, not global STEP row numbers.
                    groups = np.repeat(np.arange(len(blocks), dtype=np.int32), [len(b) for b in blocks])
                    return raw, groups
                return raw
    raise ValueError("STEP 实体仍有曲面未能三角化，请减小弦高误差或角度")


def _border(t, count):
    """每条有向边应只出现一次，且有方向相反的配对边。"""
    e = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64, copy=False)
    code = e[:, 0] * count + e[:, 1]
    unique = np.unique(code)
    if len(unique) != len(e):
        raise ValueError("实体三角网格有重复有向边，无法确认外法线")
    return e[~np.isin(e[:, 1] * count + e[:, 0], unique, assume_unique=True)]


def _patch(loop, vertices, forbidden):
    """按相反绕序补足微小边界环。动态规划选取总面积最小的三角划分。"""
    ids = loop[::-1]
    p = vertices[ids].astype(np.float64)
    n = len(ids)
    if n < 3 or n > 64 or np.linalg.norm(np.ptp(p, axis=0)) > 0.25:
        raise ValueError("发现过大的开放边界，拒绝自动补面")
    area = np.full((n, n), np.inf)
    split = np.full((n, n), -1, dtype=int)
    for i in range(n - 1):
        area[i, i + 1] = 0
    for d in range(2, n):
        for i in range(n - d):
            j = i + d
            if d < n - 1 and (ids[i], ids[j]) in forbidden:
                continue
            cross = np.cross(p[i+1:j] - p[i], p[j] - p[i])
            costs = np.linalg.norm(cross, axis=1)
            costs[costs == 0] = np.inf
            costs += area[i, i+1:j] + area[i+1:j, j]
            k = int(costs.argmin())
            area[i, j], split[i, j] = costs[k], i + 1 + k
    if not np.isfinite(area[0, -1]):
        raise ValueError("无法找到不退化的边界补片")
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j > i + 1:
            k = split[i, j]
            yield ids[i], ids[k], ids[j]
            stack.extend([(i, k), (k, j)])


def _closed_mesh(raw, face_ids=None):
    """在最终 float32 精度下焊接同位顶点，检查边配对、绕序和有符号体积。"""
    raw[raw == 0] = 0  # 统一正负零，再按三个单精度坐标的字节比较。
    values, ids = np.unique(raw.reshape(-1, 3).view("V12").ravel(), return_inverse=True)
    vertices = values.view(np.float32).reshape(-1, 3)
    t = ids.reshape(-1, 3)
    valid = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    t = t[valid]
    if face_ids is not None:
        face_ids = np.asarray(face_ids, dtype=np.int32)[valid]
    border = _border(t, len(vertices))
    added = []
    if len(border):
        graph = dict(map(tuple, border))
        if len(graph) != len(border) or set(graph) != set(graph.values()):
            raise ValueError("存在分叉的开放边界，无法安全修补")
        near = t[np.isin(t, border[:, 0]).any(axis=1)]
        edges = near[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        forbidden = set(map(tuple, edges)) | set(map(tuple, edges[:, ::-1]))
        while graph:
            a, b = graph.popitem()
            ring = [a]
            while b != a:
                ring.append(b)
                b = graph.pop(b)
            added.extend(_patch(ring, vertices, forbidden))
        t = np.vstack((t, added))
        if len(_border(t, len(vertices))):
            raise ValueError("补面后网格仍有开口")
    mesh = vertices[t]
    a, b, c = mesh.astype(np.float64).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    if not np.all(np.any(normal != 0, axis=1)):
        raise ValueError("三角网格存在共线顶点")
    signed = np.sum((a - a.mean(axis=0)) * normal) / 6
    if signed < 0:
        mesh = mesh[:, ::-1]
    result = np.ascontiguousarray(mesh), len(added), float(abs(signed))
    if face_ids is None:
        return result
    # Repair patches have no source CAD face. They remain individually pickable.
    if added:
        face_ids = np.concatenate((face_ids, np.full(len(added), -1, np.int32)))
    return (*result, face_ids)


def load_step(path, deflection=0.025, angle=0.16):
    """读取自包含 STEP 装配中所有实体，线性公差单位 mm，角度单位 rad。"""
    if not math.isfinite(deflection) or deflection <= 0 or not 0 < angle < math.pi:
        raise ValueError("弦高误差须为正，角度须在 0 到 π 之间")
    parts = []
    for name, solid in _instances(path):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(solid, box, False, False)
        bbox = np.array([box.CornerMin().Coord(), box.CornerMax().Coord()])
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props, 1e-7, True, False)
        vol = abs(props.Mass())
        try:
            mesh, patched, mesh_vol, face_ids = _closed_mesh(
                *_triangulate(solid, deflection, angle, with_faces=True))
        except ValueError as exc:
            raise ValueError(f"{name} 网格生成失败，{exc}") from exc
        if not vol > 0 or not mesh_vol > 0:
            raise ValueError(f"{name} 不是有效的封闭实体")
        parts.append(dict(name=name, mesh=mesh, face_ids=face_ids, volume=vol, bbox=bbox,
                          centroid=np.array(props.CentreOfMass().Coord()),
                          patched=patched, mesh_volume=mesh_vol))
    if not parts:
        raise ValueError("未在 STEP 文件中找到实体")
    return parts


def _checked_face_ids(values, n):
    a = np.asarray(values)
    if (a.shape != (n,) or a.dtype.kind not in ('i', 'u') or
            np.any(a < -1) or np.any(a > np.iinfo(np.int32).max)):
        raise ValueError("STEP 局部面编号无效或与网格不匹配")
    return np.ascontiguousarray(a, dtype=np.int32)


def save_cache(path, parts):
    """以纯数值数组和 Unicode 字符串保存网格，不存储 Python 对象。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {"names": np.array([p["name"] for p in parts], dtype=str),
              "volume": np.array([p["volume"] for p in parts], dtype=float),
              "bbox": np.array([p["bbox"] for p in parts], dtype=float)}
    for key in ("centroid", "patched", "mesh_volume"):
        if all(key in p for p in parts):
            fields[key] = np.array([p[key] for p in parts], dtype=int if key == "patched" else float)
    for i, part in enumerate(parts):
        fields[f"mesh{i}"] = np.ascontiguousarray(part["mesh"], dtype=np.float32)
        if part.get("face_ids") is not None:
            fields[f"face_ids{i}"] = _checked_face_ids(part["face_ids"], len(part["mesh"]))
    with path.open("wb") as stream:
        np.savez_compressed(stream, **fields)


def load_cache(path):
    """读取网格缓存，始终禁止 pickle 反序列化。"""
    with np.load(path, allow_pickle=False) as data:
        parts = []
        names, boxes, volumes = data["names"], data["bbox"], data["volume"]
        if (names.ndim != 1 or boxes.shape != (len(names), 2, 3)
                or boxes.dtype.kind not in 'fiu' or not np.isfinite(boxes).all()
                or np.any(boxes[:, 0] > boxes[:, 1])):
            raise ValueError("网格包围盒无效，请检查 NPZ 文件或重新导入 STEP。")
        optional = {k: data[k] for k in ("centroid", "patched", "mesh_volume") if k in data.files}
        for i, name in enumerate(names):
            mesh = np.ascontiguousarray(data[f"mesh{i}"], dtype=np.float32)
            if mesh.ndim != 3 or mesh.shape[1:] != (3, 3) or not len(mesh) or not np.isfinite(mesh).all():
                raise ValueError(f"缓存中的 {name} 网格无效")
            part = dict(name=str(name), mesh=mesh, volume=float(volumes[i]), bbox=boxes[i])
            if f"face_ids{i}" in data.files:
                part["face_ids"] = _checked_face_ids(data[f"face_ids{i}"], len(mesh))
            for key, values in optional.items():
                part[key] = values[i] if key == "centroid" else values[i].item()
            parts.append(part)
    return parts
