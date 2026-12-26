"""Desktop project settings that can be edited before importing a model."""

from copy import deepcopy
from functools import lru_cache
import sys

import numpy as np

import adaptive_trace
import assembly
from camera_model import camera
from light_sources import summary
from raylab_ai import schema


def blank_project():
    return dict(assembly.default_project(), draft=True, cutoff=1e-8, exponent=1.0)


def is_draft(cfg):
    return isinstance(cfg, dict) and cfg.get('draft') is True


@lru_cache(None)
def _validator():
    """Use the project's field definitions and strict integer type without changing them."""
    from jsonschema import validators

    base = schema.validator('project')
    required = blank_project().keys()
    allowed = required | schema.lamp.keys() | schema.sampling.keys() | {'camera', 'extra_sources'}
    fields = {k: v for k, v in base.schema['properties'].items() if k in allowed}
    fields.update(draft=schema.one(True), cache=schema.one(''), materials=schema.arr({}, 0, 0),
                  roi_mode=schema.one('circle'))
    # Bounds alone do not reject NaN. All numbers must be usable by the desktop's
    # double-precision editors, including those in disabled lamps and cameras.
    limit = sys.float_info.max
    types = base.TYPE_CHECKER.redefine(
        'number', lambda _, v: type(v) in (int, float) and -limit <= v <= limit
    )
    return validators.extend(type(base), type_checker=types)(schema.obj(fields, required))


def validate_draft(cfg):
    if not is_draft(cfg):
        raise ValueError('缺少空白工程标识。')
    error = next(_validator().iter_errors(cfg), None)
    if error is not None:
        raise ValueError(f'空白工程 {error.json_path} 参数无效，{error.message[:240]}')
    if cfg['width'] <= 0 or cfg['roi'] <= 0 or cfg['angle'] <= 0:
        raise ValueError('接收面边长、评价区半径和观察半角必须为正数。')
    if cfg['cutoff'] >= 1:
        raise ValueError('光线权重阈值必须小于 1。')
    camera(cfg)
    adaptive_trace.settings(cfg)
    # Editing may temporarily turn off all lights. With no parts, the only
    # valid source medium is air, even for a disabled emitter.
    summary(cfg)


def attach_model(draft, imported):
    """Apply a draft to an assembly.import_project result, leaving both inputs intact."""
    validate_draft(draft)
    defaults = blank_project()
    auto = {k for k in ('source', 'detector', 'width', 'roi') if draft[k] == defaults[k]}
    if draft.get('extra_sources'):
        # The first lamp is an array anchor, even if the user placed it at the origin.
        auto.discard('source')
    cfg = deepcopy(imported)
    for key, value in draft.items():
        if key not in ('draft', 'cache', 'materials') and key not in auto:
            cfg[key] = deepcopy(value)

    # import_project places the first lamp and screen just outside the Y bounds.
    # Repeat that fit along the chosen axis, including its sign, for other views.
    if cfg['axis'] != '+Y' and auto.intersection(('source', 'detector')):
        boxes = np.asarray([p['bbox'] for p in assembly.get_parts(imported)], dtype=float)
        lo, hi = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
        axis = 'XYZ'.index(cfg['axis'][1])
        sign = 1 if cfg['axis'][0] == '+' else -1
        center = (lo + hi) / 2
        for key, side, margin in (('source', -sign, 0.05), ('detector', sign, 0.001)):
            if key in auto:
                pos = center.copy()
                edge = lo[axis] if side < 0 else hi[axis]
                pos[axis] = edge + side * margin * imported['width']
                cfg[key] = pos.tolist()

    # Respect a custom width or radius when the other value is model-dependent.
    if cfg['roi'] > cfg['width'] / 2:
        if 'roi' in auto:
            cfg['roi'] = 0.4 * cfg['width']
        elif 'width' in auto:
            cfg['width'] = 2 * cfg['roi']
    schema.validate(cfg, 'project')
    return cfg
