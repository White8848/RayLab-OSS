"""Reusable optical parameter snapshots and RayLab.materials/1 JSON / CSV interchange."""
import csv
from functools import lru_cache
from io import StringIO
from itertools import count
import json
from pathlib import Path

from PyQt5.QtCore import QIODevice, QSaveFile

from raylab_ai import schema
from raylab_ai.project import parse
from surface_tools import number, validate_curve


KINDS = {'opaque': '不透光 · 反射与吸收', 'glass': '透光 · 折射及体散射', 'ignore': '忽略此实体'}
# label, unit, minimum, maximum, step, default, applicable kind
FIELDS = {
    'rho': ('半球反射率', '0–1', 0., 1., .01, .65, 'opaque'),
    'specular': ('镜面占反射比', '0–1', 0., 1., .01, 0., 'opaque'),
    'ior': ('折射率 n', '', 1., 10., .01, 1.5, 'glass'),
    'mu_a': ('吸收系数 μa', 'mm⁻¹', 0., 1e5, .001, 0., 'glass'),
    'mu_s': ('散射系数 μs · 3‰', 'mm⁻¹', 0., 1e5, .1, 0., 'glass'),
    'loading': ('扩散粉比例', '‰', 0., 1000., .1, 3., 'glass'),
    'g': ('各向异性 g', '', -.999, .999, .01, 0., 'glass'),
}
_LIBRARY_FIELDS = {'kind', 'roughness', 'curve', 'spectral', 'optical_ref'} | set(FIELDS)


@lru_cache(None)
def _ref_validator():
    # Apply the same strict integer rule to libraries and project files.
    return schema.validator('project').evolve(schema=schema.optical_ref)


def _optics(m):
    """Strip part identity and all geometry-dependent assignments before copying."""
    if not isinstance(m, dict) or not isinstance(m.get('kind'), str) or m['kind'] not in KINDS:
        raise ValueError('材料类型应为 opaque、glass 或 ignore')
    d = dict(kind=m['kind'], roughness=number(m.get('roughness', 0.), 0., 45., '粗糙度'),
             curve=validate_curve(m.get('curve', [])), spectral={})
    if 'optical_ref' in m:
        ref = m['optical_ref']
        if not _ref_validator().is_valid(ref):
            raise ValueError('材料来源需要 1–60 位小写字母、数字或短横线组成的编号，以及 3 个 400–700 nm 整数波长')
        d['optical_ref'] = dict(id=ref['id'], rgb_nm=list(ref['rgb_nm']))
    for key, (title, _, lo, hi, _, default, _) in FIELDS.items():
        d[key] = number(m.get(key, default), lo, hi, title)
    channels = m.get('spectral', {})
    if not isinstance(channels, dict) or set(channels) - set('RGB'):
        raise ValueError('分色覆盖只接受 R、G、B 三列')
    for ch, values in channels.items():
        if not isinstance(values, dict) or set(values) - set(FIELDS):
            raise ValueError(f'{ch} 通道中有不支持的属性')
        for key, value in values.items():
            title, _, lo, hi = FIELDS[key][:4]
            d['spectral'].setdefault(ch, {})[key] = number(value, lo, hi, f'{ch} 通道{title}')
    return d


def _library_data(entries):
    if not isinstance(entries, dict):
        raise ValueError('材料库须按名称组织材料')
    result = {}
    for name, data in entries.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 80 or name != name.strip() or '\0' in name:
            raise ValueError('材料名须为 1 至 80 个字符，首尾不能留空格')
        # JSON can carry lone UTF-16 surrogates which cannot be re-exported as UTF-8.
        name.encode('utf-8')
        if not isinstance(data, dict) or set(data) - _LIBRARY_FIELDS:
            raise ValueError(f'“{name}”含有不支持的字段，材料库仅保存光学参数')
        try:
            result[name] = _optics(data)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'“{name}”参数无效，{exc}') from exc
    return result


def merge_library(current, incoming, conflict):
    """Resolve collisions without mutating inputs or taking an incoming material's name."""
    if conflict not in ('replace', 'skip', 'copy'):
        raise ValueError('请选择覆盖、跳过或保留两份')
    merged = _library_data(current)
    added = _library_data(incoming)
    reserved = merged.keys() | added.keys()
    for name, entry in added.items():
        if name in merged:
            if conflict == 'skip':
                continue
            if conflict == 'copy':
                for i in count(2):
                    suffix = f' ({i})'
                    candidate = name[:80 - len(suffix)].rstrip() + suffix
                    if candidate not in reserved:
                        name = candidate
                        reserved.add(name)
                        break
        merged[name] = entry
    return merged


_TYPES = {'opaque': '不透光', 'glass': '透光', 'ignore': '忽略'}
_BASE = {k: title + (f' ({unit})' if unit and unit != '0–1' else '')
         for k, (title, unit, *_) in FIELDS.items()}
_RGB = {f'{ch}_{k}': (ch, k) for ch in 'RGB' for k in FIELDS}
_REFERENCE = {'source_id': '来源编号', **{f'{ch}_nm': f'{ch} 波长 (nm)' for ch in 'RGB'}}
# Keep each cell below Excel's text limit even for 4096 full-precision pairs.
_CHUNK = 512
_CURVES = ['curve'] + [f'curve{i}' for i in range(2, 4096 // _CHUNK + 1)]
_COLUMNS = {
    'name': '材料名称', 'kind': '材料类型', **_BASE, 'roughness': '表面粗糙度 (° RMS)',
    **{k: f'{ch} {_BASE[field]}' for k, (ch, field) in _RGB.items()},
    **{k: '漫反射曲线(JSON)' + k[5:] for k in _CURVES},
    **_REFERENCE,
}
_TEXT_PREFIXES = "'=+-@＝＋－＠"


def _csv_text(value):
    # Escape potential formulas and literal leading apostrophes reversibly.
    return "'" + value if value[0] in _TEXT_PREFIXES else value


def _read_text(value):
    return value[1:] if len(value) > 1 and value[0] == "'" and value[1] in _TEXT_PREFIXES else value


def _csv_bytes(entries):
    stream = StringIO(newline='')
    writer = csv.writer(stream)
    longest = max((len(m['curve']) for m in entries.values()), default=0)
    chunks = max(1, (longest + _CHUNK - 1) // _CHUNK)
    with_refs = any('optical_ref' in m for m in entries.values())
    columns = ['name', 'kind', *_BASE, 'roughness', *_RGB, *_CURVES[:chunks]]
    if with_refs:
        columns.extend(_REFERENCE)
    writer.writerow([_COLUMNS[k] for k in columns])
    for name, m in entries.items():
        cells = [_csv_text(name), _TYPES[m['kind']], *(m[k] for k in _BASE), m['roughness']]
        cells.extend(m['spectral'].get(ch, {}).get(key, '') for ch, key in _RGB.values())
        for start in range(0, chunks * _CHUNK, _CHUNK):
            points = m['curve'][start:start + _CHUNK]
            cells.append(json.dumps(points, separators=(',', ':')) if points else '')
        if with_refs:
            ref = m.get('optical_ref')
            cells.extend([_csv_text(ref['id']), *ref['rgb_nm']] if ref else [''] * len(_REFERENCE))
        writer.writerow(cells)
    return stream.getvalue().encode('utf-8-sig')


def _read_csv(stream):
    reader = csv.reader(stream, strict=True)
    fields = {title: key for key, title in _COLUMNS.items()}
    types = {title: key for key, title in _TYPES.items()}
    entries = {}
    try:
        header = [fields.get(s.strip(), s.strip()) for s in next(reader, [])]
        if len(set(header)) != len(header):
            raise ValueError('表头中有重复的列')
        if not {'name', 'kind'}.issubset(header):
            raise ValueError('至少需要材料名称和材料类型两列')
        for key in header:
            if key not in _COLUMNS:
                raise ValueError(f'无法识别列“{key}”，请使用导出的 CSV 表头')
        for row in reader:
            if not any(row):
                continue
            if len(row) != len(header):
                raise ValueError('列数与表头不一致')
            cells = dict(zip(header, row))
            name = _read_text(cells.pop('name'))
            if name in entries:
                raise ValueError(f'材料名“{name}”重复')
            kind = cells.pop('kind').strip()
            m = dict(kind=types.get(kind, kind), spectral={}, curve=[])
            source, *waves = (cells.pop(key, '').strip() for key in _REFERENCE)
            if source or any(waves):
                if not source or not all(w.isdecimal() for w in waves):
                    raise ValueError('请同时填写来源编号和 R、G、B 三个整数波长，或将这四列全部留空')
                m['optical_ref'] = dict(id=_read_text(source), rgb_nm=[int(w) for w in waves])
            for key in _CURVES:
                raw = cells.pop(key, '').strip()
                if raw:
                    points = parse(raw)
                    if not isinstance(points, list):
                        raise ValueError('散射曲线须为 JSON 数组')
                    m['curve'].extend(points)
            for key, value in cells.items():
                if not value.strip():
                    continue
                try:
                    value = float(value)
                except ValueError:
                    raise ValueError(f'“{_COLUMNS[key]}”需要数字或留空') from None
                if key in _RGB:
                    ch, field = _RGB[key]
                    m['spectral'].setdefault(ch, {})[field] = value
                else:
                    m[key] = value
            entries.update(_library_data({name: m}))
    except (csv.Error, ValueError) as exc:
        raise ValueError(f'CSV 第 {reader.line_num} 行，{exc}') from exc
    return entries


def _format(path):
    suffix = Path(path).suffix.lower()
    if suffix not in ('.json', '.csv'):
        raise ValueError('材料库文件扩展名须为 .json 或 .csv')
    return suffix


def load_library(path):
    try:
        if _format(path) == '.csv':
            with Path(path).open(encoding='utf-8-sig', newline='') as stream:
                return _read_csv(stream)
        doc = parse(Path(path).read_text(encoding='utf-8-sig'))
    except RecursionError as exc:
        raise ValueError('材料数据的嵌套层数过多') from exc
    except UnicodeError as exc:
        raise ValueError('请使用 UTF-8 编码保存材料库') from exc
    if (not isinstance(doc, dict) or doc.get('format') != 'RayLab.materials/1'
            or set(doc) != {'format', 'materials'}):
        raise ValueError('需要 RayLab.materials/1 格式的 JSON 材料库')
    return _library_data(doc['materials'])


def save_library(path, entries):
    """Write a whole validated document or leave the old one untouched."""
    materials = _library_data(entries)
    if _format(path) == '.csv':
        content = _csv_bytes(materials)
    else:
        doc = {'format': 'RayLab.materials/1', 'materials': materials}
        content = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    file = QSaveFile(str(path))
    if not file.open(QIODevice.WriteOnly) or file.write(content) != len(content) or not file.commit():
        raise OSError(file.errorString())
