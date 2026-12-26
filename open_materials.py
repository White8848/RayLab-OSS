"""Visible optical constants from the CC0 RefractiveIndex.INFO database.

The ray tracer consumes independent RGB properties, not wavelength functions.
The reference describes the starting sample; the editable snapshot is authoritative.
"""
from bisect import bisect_left
from dataclasses import dataclass
from math import pi, sqrt
from urllib.parse import quote

from optical_data import COMMIT, RECORDS


DEFAULT_RGB = (630, 530, 460)
BASE_NM = 587.6


def absorption_mm(k, nm):
    """Intensity attenuation coefficient (mm⁻¹) for vacuum wavelength in nm."""
    return 4 * pi * k * 1e6 / nm


def _dispersion(formula, coefficients, um):
    # Numbering and wavelength units follow database/doc/Dispersion formulas.pdf.
    pairs = zip(coefficients[1::2], coefficients[2::2])
    constant = coefficients[0]
    if formula in (1, 2):
        w2 = um * um
        return sqrt(1 + constant + sum(a * w2 / (w2 - (b*b if formula == 1 else b))
                                       for a, b in pairs))
    if formula in (3, 5):
        value = constant + sum(a * um ** b for a, b in pairs)
        return sqrt(value) if formula == 3 else value
    raise ValueError(f'不支持的色散公式 {formula}')


@dataclass(frozen=True)
class OpticalRecord:
    id: str
    group: str
    name: str
    sample: str
    citation: str
    path: str
    low: int
    high: int
    aliases: str = ''
    formula: int = 0
    coefficients: tuple = ()
    points: tuple = ()
    indices: tuple = ()
    extinction: tuple = ()

    @property
    def url(self):
        return ('https://github.com/polyanskiy/refractiveindex.info-database/blob/'
                + COMMIT + '/database/data/' + quote(self.path))

    def at(self, nm):
        """Interpolate n and k separately. An absent k is distinct from zero."""
        if not self.low <= nm <= self.high:
            raise ValueError(f'{self.name} 仅支持 {self.low}–{self.high} nm')

        def interpolate(values):
            i = bisect_left(self.points, nm)
            if self.points[i] == nm:
                return values[i]
            left, right = self.points[i-1:i+1]
            return values[i-1] + (values[i] - values[i-1]) * ((nm - left) / (right - left))

        n = (_dispersion(self.formula, self.coefficients, nm / 1000)
             if self.formula else interpolate(self.indices))
        return n, interpolate(self.extinction) if self.extinction else None

    def parameters(self, nm):
        n, k = self.at(nm)
        result = {'ior': round(n, 9)}
        if k is not None:
            result['mu_a'] = float(f'{absorption_mm(k, nm):.9g}')
        return result

    def material(self, rgb=DEFAULT_RGB):
        """Initial clear, smooth part. Missing absorption defaults to zero."""
        if len(rgb) != 3 or any(type(nm) is not int for nm in rgb):
            raise ValueError('需要三个以 nm 为单位的整数波长')
        return dict(kind='glass', loading=0., **self.parameters(BASE_NM),
                    spectral={ch: self.parameters(nm) for ch, nm in zip('RGB', rgb)},
                    optical_ref={'id': self.id, 'rgb_nm': list(rgb)})


CATALOG = {key: OpticalRecord(id=key, **spec) for key, spec in RECORDS.items()}
