"""Regenerate optical_data.py from the pinned RefractiveIndex.INFO ZIP.

Developer tool only. Requires PyYAML. Run python packaging/optical_catalog.py FILE.zip
with https://codeload.github.com/polyanskiy/refractiveindex.info-database/zip/<COMMIT>.
Keep the source grid (including the two bracketing samples) rather than resampling
the tables for distribution. No source file is extracted or executed.
"""
from bisect import bisect_left, bisect_right
from math import ceil, floor, isfinite
from pathlib import Path
from sys import argv
from textwrap import fill
from zipfile import ZipFile

import yaml


COMMIT = 'e6d15e364f70de1cad8a96a20f75689f2fba8b21'
PREFIX = f'refractiveindex.info-database-{COMMIT}/database/data/'


def read_spectrum(archive, path):
    raw = archive.read(PREFIX + path).decode('utf-8')
    if 'CC0 1.0' not in raw:
        raise ValueError(f'Check license of {path}')
    result = {}
    low, high = 400, 700
    for data in yaml.safe_load(raw)['DATA']:
        kind = data['type']
        if kind.startswith('formula '):
            code = int(kind.split()[1])
            coefficients = tuple(map(float, data['coefficients'].split()))
            assert code in (1, 2, 3, 5) and len(coefficients) % 2
            result.update(formula=code, coefficients=coefficients)
            a, b = (round(float(x) * 1000, 8) for x in data['wavelength_range'].split())
        else:
            assert kind in ('tabulated nk', 'tabulated n', 'tabulated k')
            assert 'points' not in result
            rows = [tuple(map(float, line.split())) for line in data['data'].splitlines() if line.strip()]
            assert all(len(row) == len(kind.split()[1]) + 1 and all(map(isfinite, row)) for row in rows)
            nm = tuple(round(row[0] * 1000, 8) for row in rows)
            assert all(x < y for x, y in zip(nm, nm[1:]))
            a, b = nm[0], nm[-1]
            cut = slice(max(0, bisect_right(nm, low) - 1), bisect_left(nm, high) + 1)
            result['points'] = nm[cut]
            # König supplies both an index formula and tabular values of n,k.
            if 'n' in kind.split()[1] and 'formula' not in result:
                result['indices'] = tuple(row[1] for row in rows[cut])
            if 'k' in kind.split()[1]:
                result['extinction'] = tuple(row[-1] for row in rows[cut])
        low, high = max(low, ceil(a)), min(high, floor(b))
    assert low <= 460 and high >= 630
    assert 'indices' in result or 'formula' in result
    return dict(low=low, high=high, **result)


def catalog(archive):
    records = {}

    def add(key, name, sample, citation, folder, page, aliases=''):
        assert key not in records and all(r['name'] != name for r in records.values())
        path = folder + ('/nk/' + page if page else '') + '.yml'
        records[key] = dict(group=group, name=name, sample=sample, citation=citation,
                            path=path, aliases=aliases, **read_spectrum(archive, path))

    pmma = 'organic/(C5H8O2)n - poly(methyl methacrylate)'
    pc = 'organic/(C16H14O3)n - polycarbonate'
    ps = 'organic/(C8H8)n - polystyrene'
    pdms = 'organic/(C2H6OSi)n - polydimethylsiloxane'
    commercial = 'other/commercial polymers/'
    zhang = 'Zhang 等 (2020)'
    sultanova = 'Sultanova 等 (2009)'
    bodurov = 'Bodurov 等 (2016)'
    acrylic = '亚克力 有机玻璃 聚甲基丙烯酸甲酯 acrylic'
    group = '光学塑料'
    for key, name, sample, folder, page, aliases in [
        ('pmma-mitsubishi', 'PMMA · 三菱', 'Mitsubishi，日本', pmma, 'Zhang-Mitsubishi', acrylic),
        ('pmma-tomson', 'PMMA · Tomson', 'Tomson，中国', pmma, 'Zhang-Tomson', acrylic),
        ('pc-dedicated', 'PC · Dedicated', 'Dedicated Plastic，中国', pc, 'Zhang', '聚碳酸酯'),
        ('ps-huineng', 'PS · Huineng', 'ShanghaiHuineng Industry，中国', ps, 'Zhang', '聚苯乙烯'),
        ('pet-chenghang', 'PET · Chenghang', 'Chenghang，中国',
         'organic/(C10H8O4)n - polyethylene terephthalate', 'Zhang', '聚酯 聚对苯二甲酸乙二醇酯'),
        ('pvc-jubang', 'PVC · Jubang', 'Jubang，中国',
         'organic/(C2H3Cl)n - polyvinyl chloride', 'Zhang', '聚氯乙烯'),
        ('pei-winning', 'PEI · Winning', 'Winning Engineering Plastic，中国',
         'organic/(C37H24O6N2)n - polyetherimide', 'Zhang', '聚醚酰亚胺'),
    ]:
        add(key, name, sample + ' · 常温常压', zhang, folder, page, aliases)
    for key, name, folder, aliases in [
        ('zeonex-e48r', 'ZEONEX E48R', commercial + 'ZeonexE48R', 'COP 环烯烃'),
        ('optorez-1330', 'Optorez 1330', commercial + 'Optorez1330', ''),
        ('nas-21', 'NAS-21', commercial + 'NAS-21', ''),
        ('san', 'SAN · 苯乙烯丙烯腈', 'other/mixed organic/(C8H8)n-(C3H3N)m', 'AS 树脂'),
        ('pmma', 'PMMA · Sultanova', pmma, acrylic),
        ('pc', 'PC · Sultanova', pc, '聚碳酸酯'),
        ('ps', 'PS · Sultanova', ps, '聚苯乙烯'),
    ]:
        add(key + '-sultanova', name, '20 °C · 实验数据拟合', sultanova, folder, 'Sultanova', aliases)
    add('pmma-beadie', 'PMMA · Beadie', '20.1 °C', 'Beadie 等 (2015)', pmma, 'Beadie', acrylic)
    add('pmma-szczurowski', 'PMMA · Szczurowski', '波兰卢布林 · 23 °C', 'Szczurowski (2013)',
        pmma, 'Szczurowski', acrylic)

    group = '薄膜与聚合物'
    for grade, note in [('S87', '增强紫外透射'), ('S88', '高紫外吸收')]:
        add('eva-' + grade.lower(), 'EVA · EVASKY ' + grade, note + ' · 室温', 'Vogt 等 (2016)',
            commercial + 'EVASKY ' + grade, 'Vogt', '乙烯 醋酸乙烯酯 封装')
    add('pmma-film', 'PMMA · 20 μm 薄膜', '玻璃基底 · 24 °C', bodurov, pmma, 'Bodurov', acrylic)
    add('pva-film', 'PVA · 10 μm 薄膜', '玻璃基底 · 24 °C', bodurov,
        'organic/(C2H4O)n - polyvinyl alcohol', 'Bodurov', '聚乙烯醇')
    add('pdla-film', 'PDLA · 45 μm 薄膜', '玻璃基底 · 24 °C', bodurov,
        'organic/(C3H4O2)n - polylactic acid', 'Bodurov', 'PLA 聚乳酸')
    add('cellulose', '纤维素 · Sultanova', '20 °C · 实验数据拟合', sultanova,
        'organic/(C6H10O5)n - cellulose', 'Sultanova')
    add('pvp-konig', 'PVP · König', '聚乙烯吡咯烷酮', 'König 等 (2014)',
        'organic/(C6H9NO)n - polyvinylpyrrolidone', 'Konig')
    add('pnipam-brasse', 'PNIPAM · Brasse', '聚 N-异丙基丙烯酰胺', 'Brasse 等 (2018)',
        'organic/(C6H11NO)n - poly(N-isopropylacrylamide)', 'Brasse')

    group = '硅胶与光学胶'
    for ratio in (5, 10, 15, 20):
        add(f'pdms-{ratio}-1', f'PDMS · {ratio}∶1', 'Dow Corning · 主剂与固化剂质量比 · 常温常压',
            zhang, pdms, f'Zhang-{ratio}-1', f'聚二甲基硅氧烷 {ratio}:1')
    for grade, maker in [('RTV 615', 'Bayer Silicones'), ('Sylgard 184', 'Dow')]:
        code = grade.replace(' ', '')
        add('pdms-' + code.lower(), 'PDMS · ' + grade, maker, 'Schneider 等 (2009)',
            pdms, 'Schneider-' + code, '聚二甲基硅氧烷')
    glue = 'other/optical adhesives/'
    add('noa-61', 'NOA-61 · Norland', 'Norland Optical Adhesive 61', 'Norland 产品资料',
        glue + 'NOA-61', 'Norland')
    add('noa-61-film', 'NOA-61 · 1 μm 薄膜', '紫外固化树脂 · 玻璃基底', 'Joseph 等 (2020)',
        glue + 'NOA-61', 'Joseph')
    for item in ('Loctite-3526', 'NOA-1348', 'NOA-170'):
        add(item.lower(), item, '2 μm 旋涂膜 · 玻璃基底', 'Iezzi 等 (2020)', glue + item, 'Iezzi')

    group = '光刻胶'
    for grade, sample in [('495', 'PMMA'), ('950', 'PMMA'), ('8.5 mEL', '共聚物'),
                          ('SU-8 2000', '环氧负胶 · 未固化'), ('SU-8 3000', '环氧负胶')]:
        add('microchem-' + grade.lower().replace(' ', '-').replace('.', '-'), 'MicroChem ' + grade,
            sample, 'MicroChem (2011)' if grade.startswith('SU') else 'MicroChem (2001)',
            'other/resists/Microchem ' + grade, 'specs')
    for grade in ('EpoClad', 'EpoCore'):
        add(grade.lower(), grade, '光波导用负胶', 'Micro resist (2015)',
            'other/resists/Micro resist ' + grade, 'specs')

    group = '光学玻璃'
    add('fused-silica', '熔融石英 · SiO₂', '20 °C', 'Malitson (1965)', 'main/SiO2', 'Malitson',
        'fused silica 二氧化硅 SiO2')
    for grade in ('N-BK7', 'N-F2', 'N-SF11', 'N-BAK4'):
        add('schott-' + grade.lower(), 'SCHOTT ' + grade, '293 K', 'SCHOTT (2017)',
            'specs/schott/optical/' + grade, None, '肖特')
    return records


def generate(path):
    with ZipFile(path) as archive:
        data = catalog(archive)
    lines = ['"""Visible subset of RefractiveIndex.INFO, CC0 1.0. See THIRD_PARTY.md.',
             'Generated by packaging/optical_catalog.py. Tabulated wavelengths in nm.',
             '"""', '', f'COMMIT = {COMMIT!r}', 'RECORDS = {']
    for key, spec in data.items():
        lines.append(f'    {key!r}: dict(')
        for field, value in spec.items():
            if not value:
                continue
            line = f'        {field}={value!r},'
            if isinstance(value, tuple):
                line = fill(line, width=108, subsequent_indent='            ', break_long_words=False)
            lines.append(line)
        lines.append('    ),')
    lines.append('}')
    destination = Path(__file__).resolve().parents[1] / 'optical_data.py'
    destination.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print(f'Compiled {len(data)} records from {COMMIT}.')


if __name__ == '__main__':
    generate(argv[1])
