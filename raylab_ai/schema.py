"""The application and published JSON Schemas use the same definitions."""

import json
import math
from pathlib import Path
from functools import lru_cache


def obj(fields, required=()):
    return dict(type="object", properties=fields, required=list(required), additionalProperties=False)


def arr(item, lo=0, hi=None):
    return dict(type="array", items=item, minItems=lo, **({} if hi is None else {'maxItems': hi}))


def num(lo=None, hi=None, unit=None, integer=False):
    d = dict(type='integer' if integer else 'number')
    if lo is not None:
        d['minimum'] = lo
    if hi is not None:
        d['maximum'] = hi
    if unit:
        d['description'] = unit
    return d


def integer(lo=0, hi=None):
    return num(lo, hi, integer=True)


def one(*opts):
    return dict(enum=list(opts))


def mapping(spec):
    return dict(type='object', additionalProperties=spec)


text = dict(type='string', minLength=1)
boolean = dict(type='boolean')
vec = arr(num(), 3, 3)
unit = num(0, 1)
uint = integer(0, 2**32 - 1)
rays = integer(1, 100_000_000)
curve = arr(arr(num(), 2, 2), 0, 4096)
rough = num(0, 45, 'RMS °')
sel = obj(
    dict(
        type=one('cad', 'all', 'triangle', 'plane', 'smooth'),
        id=integer(),
        seed=integer(),
        tag=text,
        angle=num(0, 180),
    ),
    ['type'],
)
skin = obj(
    dict(
        name=dict(type='string'),
        mode=one('interface', 'coat'),
        selector=sel,
        rho=unit,
        specular=unit,
        roughness=rough,
        curve=curve,
    ),
    ['mode', 'selector'],
)
optics = dict(
    loading=num(0, 1000, '‰'),
    ior=num(1, 10),
    rho=unit,
    specular=unit,
    mu_s=num(0, 1e5, 'mm⁻¹ at 3‰'),
    mu_a=num(0, 1e5, 'mm⁻¹'),
    g=num(-0.999, 0.999),
)
optical_ref = obj(
    dict(
        id={'type': 'string', 'minLength': 1, 'maxLength': 60, 'not': {'pattern': '[^a-z0-9-]'}},
        rgb_nm=arr(integer(400, 700), 3, 3),
    ),
    ['id', 'rgb_nm'],
)
mat = obj(
    dict(
        **optics,
        name=text,
        library_name=dict(type='string', minLength=1, maxLength=80),
        optical_ref=optical_ref,
        parent=integer(-1),
        interface=one('ideal', 'fresnel'),
        kind=one('glass', 'opaque', 'ignore'),
        roughness=rough,
        curve=curve,
        spectral=obj({c: obj(optics) for c in 'RGB'}),
        surfaces=arr(skin),
    ),
    ['name', 'kind', 'rho', 'specular', 'mu_s', 'mu_a', 'ior', 'g'],
)
lamp = dict(
    source=vec,
    mcd=arr(num(0), 3, 3),
    rotation=num(),
    led_size=num(0),
    exponent=num(0.01, 100),
    enabled=boolean,
    tilt=num(0, 180),
    azimuth=num(),
    source_mode=one('cosine', 'angular', 'rays'),
    angle_csv=text,
    source_medium=integer(-1),
    angle_policy=one('strict', 'zero', 'hold'),
    angle_flux_lm=dict(anyOf=[num(0), dict(type='null')]),
    ray_csv=text,
    ray_flux_lm=num(0),
    die_layout=arr(arr(num(), 4, 4), 3, 3),
)
adaptive = dict(
    auto_mode=one('fixed', 'adaptive'),
    auto_batch=rays,
    auto_min=integer(6, 1000),
    auto_max=integer(6, 1000),
    auto_uniformity=num(0.0001, 100, 'percentage points'),
    auto_brightness=num(0.0001, 100, '%'),
)
sampling = dict(rays=rays, seed=uint, **adaptive)
hardware = dict(
    backend=one('cpu', 'cuda', 'optix', 'metal', 'auto'),
    strict_backend=boolean,
    cpu_threads=integer(0, 256),
    gpu_device=integer(-1),
)
project = obj(
    dict(
        cache=text,
        materials=arr(mat, 1),
        **lamp,
        **sampling,
        **hardware,
        extra_sources=arr(obj(lamp, ['source', 'mcd'])),
        axis=one('+X', '+Y', '+Z', '-X', '-Y', '-Z'),
        detector=vec,
        width=num(0),
        roi=num(0),
        angle=num(0, 90),
        pixels=integer(3, 2048),
        max_bounces=integer(1, 1024),
        cutoff=num(0, 1),
        roi_mode=one('face', 'circle'),
        roi_face=obj(dict(id=integer(), part=integer(), sight=obj(dict(
            enabled=boolean, axis=one('+X', '+Y', '+Z', '-X', '-Y', '-Z'), plane=num()
        ), ['enabled', 'axis', 'plane'])), ['id', 'part']),
        incident_face=obj(dict(id=integer(), part=integer()), ['id', 'part']),
        extra_incident_faces=arr(obj(dict(id=integer(), part=integer()), ['id', 'part']), 0, 511),
        watch_faces=arr(obj(dict(id=integer(), part=integer(), name=text), ['id', 'part', 'name']), 0, 512),
        contacts=arr(
            obj(dict(a=integer(), b=integer(), mode=one('air', 'bonded')), ['a', 'b', 'mode']), 0, 1024
        ),
        aux_screen=obj(dict(name=text, center=vec, width=num(0)), ['name', 'center', 'width']),
        lt_reference=obj(dict(path=text, receiver=text, resolution=one('0.125', 'native', '1'))),
        camera=obj(dict(enabled=boolean, distance=num(), diameter=num(), u=num(), v=num(), focal=num())),
    ),
    'cache materials source mcd led_size rotation axis detector width roi angle pixels rays max_bounces seed'.split(),
)
geo = obj(
    dict(
        step=text,
        part=text,
        solid=integer(),
        shape=one('frustum', 'prism', 'profile', 'asphere', 'freeform'),
        radius_v_mm=num(0.005),
        local_deflection_mm=num(0.0001, 1),
        local_angle_rad=num(0.01, 1),
        rotation_deg=num(-360, 360),
        control=arr(arr(unit, 4, 25), 4, 25),
        radius_mm=num(0.005),
        height_mm=num(),
        center_mm=vec,
        thickness_mm=num(0.05),
        min_wall_mm=num(0.01),
        flat_fraction=unit,
        deflection_mm=num(0.0001, 1),
        angle_rad=num(0.01, 1),
        gap_mm=num(0),
        power=num(1, 6),
        length_mm=num(0.01),
        profile=arr(arr(unit, 2, 2), 2, 64),
        rows=integer(1, 64),
        columns=integer(1, 64),
        pitch_mm=num(0.001),
    ),
    'step part center_mm radius_mm height_mm thickness_mm'.split(),
)
roles = mapping(dict(anyOf=[text, integer()]))
recipe = obj(
    dict(
        schema_version=one('2.0'),
        extends=text,
        name=text,
        roles=roles,
        geometry=geo,
        overrides=mapping(dict(anyOf=[num(), text, boolean, vec])),
        solver=obj(dict(**sampling, **hardware)),
    ),
    ['schema_version', 'extends'],
)
verified = obj(dict(seeds=dict(**arr(uint, 2, 16), uniqueItems=True), **adaptive), ['seeds'])
constraints = obj(
    dict(
        min_brightness_cd_m2=num(0),
        min_wall_thickness_mm=num(0.01),
        max_center_error=num(0),
        min_efficiency=unit,
    )
)
task = obj(
    dict(
        schema_version=one('2.0'),
        project=text,
        objective=one('maximize_uniformity', 'maximize_brightness'),
        constraints=constraints,
        variables=dict(**mapping(arr(num(), 1, 256)), minProperties=1, maxProperties=32),
        algorithm=one('sculpt', 'bayes', 'latin'),
        sculpt_span_mm=num(0.001, 100),
        preview_rays=rays,
        preview_factor=integer(1, 64),
        iterations=integer(1, 100),
        population=integer(2, 512),
        screen_rays=rays,
        seed=uint,
        verification=verified,
        finalists=integer(1, 16),
        backend=hardware['backend'],
        search_seed=uint,
    ),
    ['schema_version', 'project', 'variables', 'screen_rays', 'seed'],
)
schemas = {'project': project, 'recipe': recipe, 'task': task}
for name, d in schemas.items():
    d.update({'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'RayLab ' + name + ' v2'})
    d['properties']['$schema'] = text


@lru_cache(None)
def effective_schema(kind):
    """Expose extensions only if the installed transport actually consumes them."""
    from copy import deepcopy
    from light_sources import KEYS

    if kind != 'project' or 'source_medium' not in KEYS:
        return schemas[kind]
    data = deepcopy(project)
    fields = data['properties']
    for src in (fields, fields['extra_sources']['items']['properties']):
        src.update(
            angle_policy=one('strict', 'zero', 'hold'),
            source_medium=integer(-1),
            angle_flux_lm=dict(anyOf=[num(0), dict(type='null')]),
        )
    from assembly_gpu import SceneParams

    if hasattr(SceneParams, 'contacts'):
        fields['materials']['items']['properties'].update(
            interface=one('ideal', 'fresnel'), parent=integer(-1)
        )
        face = obj(dict(id=integer(), part=integer(), name=text), ['part', 'id'])
        fields.update(
            contacts=arr(
                obj(dict(a=integer(), b=integer(), mode=one('air', 'bonded')), ['a', 'b', 'mode'])
            ),
            incident_face=dict(anyOf=[face, dict(type='null')]),
            extra_incident_faces=arr(face, 0, 511),
            watch_faces=arr(face, 0, 512),
            aux_screen=dict(
                anyOf=[
                    obj(dict(center=vec, width=num(0), name=text), ['center', 'width', 'name']),
                    dict(type='null'),
                ]
            ),
        )
    return data


@lru_cache(None)
def validator(kind):
    from jsonschema import Draft202012Validator, validators

    types = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda _, v: type(v) is int)
    return validators.extend(Draft202012Validator, type_checker=types)(effective_schema(kind))


def validate(data, kind):
    # JSON Schema's integer type accepts integral floats. Native counts must be ints.
    def check_values(v, path):
        if type(v) == float and not math.isfinite(v):
            raise ValueError(path + ' 非有限数值')
        if isinstance(v, dict):
            for k, w in v.items():
                check_values(w, path + '.' + k)
        if isinstance(v, list):
            for i, w in enumerate(v):
                check_values(w, f'{path}[{i}]')

    check_values(data, '$')
    error = next(validator(kind).iter_errors(data), None)
    if error is not None:
        raise ValueError(f'{kind} {error.json_path} {error.message[:360]}')


if __name__ == '__main__':
    for key, value in schemas.items():
        path = Path(__file__).resolve().parents[1] / 'ai' / 'schemas' / (key + '.schema.json')
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
