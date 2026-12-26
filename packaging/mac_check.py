"""Exercise the installed application without relying on the checkout or an existing project."""
from pathlib import Path
from contextlib import chdir
import os
import sys
import tempfile

app = Path(sys.argv[1]).resolve()
resources = app / 'Contents/Resources'
sys.path.insert(0, str(resources / 'app'))
# This check starts Python directly. Use the same plugin path as mac_launcher.m.
plugins = resources / 'python/lib/python3.12/site-packages/PyQt5/Qt5/plugins'
assert (plugins / 'platforms/libqcocoa.dylib').is_file(), plugins
os.environ['QT_PLUGIN_PATH'] = str(plugins)
os.environ['QT_QPA_PLATFORM'] = 'cocoa'
os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)

import numpy as np
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from PyQt5.QtWidgets import QApplication
import assembly
import metal_backend
import compute_device
from device_dialog import DeviceDialog
from assembly_plot import warm_view
from assembly_studio import MainWindow
from raylab import create_raw
from raylab_ai.project import open_flat
from app_paths import WORK_DIR

assert Path(sys.prefix).resolve() == resources / 'python'
assert Path(assembly.__file__).resolve().is_relative_to(resources)
for name in ('LICENSE', 'THIRD_PARTY.md'):
    assert (resources / 'app' / name).read_bytes() == (Path(__file__).resolve().parents[1] / name).read_bytes()
assert not WORK_DIR.resolve().is_relative_to(app)
assert not any((resources / 'app' / d).exists() for d in ['data', 'work', 'results', 'examples'])
shader = Path(metal_backend._LIBRARY.decode())
if shader.suffix == '.metal':
    source = shader.read_text('utf8')
    assert 'kernel void rl_metal_ray_v3(' in source and '#include "metal_shared.inc"' not in source
else:
    assert shader.read_bytes()[:4] == b'MTLB'
brand = compute_device.cpu_name()
print('CPU:', brand, flush=True)
metal_backend._bridge()  # Loading and symbol resolution are required even on a VM.
try:
    gpu = metal_backend._device_name()
except RuntimeError as error:
    if str(error) != 'No Metal device available' or metal_backend.supported_chip(brand):
        raise
    print('No GPU on this runner. Physical Metal tests unavailable.', flush=True)
else:
    print('GPU:', gpu, flush=True)
    metal_backend._check_device(gpu)
    if metal_backend.supported_chip(brand):
        assert metal_backend.probe()[0] == gpu
        print(metal_backend.benchmark())

with tempfile.TemporaryDirectory() as folder, chdir(folder):
    gui = QApplication([])
    assert gui.platformName() == 'cocoa', gui.platformName()
    win = MainWindow()
    gui.processEvents()
    assert win.import_button.isEnabled() and win.open_button.isEnabled()
    dialog = DeviceDialog(parent=win)
    assert dialog.mode.currentData() == 'cpu' and dialog.mode.findData('metal') >= 0
    dialog.mode.setCurrentIndex(dialog.mode.findData('metal'))
    print('Metal selector:', dialog.status.text())
    dialog.reject()
    win.close()
    warm_view()
    writer = STEPControl_Writer()
    assert writer.Transfer(BRepPrimAPI_MakeBox(2., 3., 4.).Shape(), STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write('cube.step') == IFSelect_RetDone
    out = Path.cwd() / 'sample'
    assert create_raw(Path.cwd() / 'cube.step', out)['parts'] == 1
    cfg = open_flat(out / 'project.json')
    cfg.update(rays=8000, pixels=21, cpu_threads=2)
    cfg['materials'][0].update(kind='glass', ior=1.5)
    result = assembly.simulate(cfg)
    assert result['compute_backend'] == 'cpu' and result['captured'] > 0
    assert np.isclose(result['emitted'], sum(result[k] for k in
                                              ('captured', 'escaped', 'absorbed', 'truncated')))
    print('Cocoa UI, viewport, STEP import, CPU trace and flux balance passed')
    if metal_backend.supported_chip(brand):
        accelerated = assembly.simulate(dict(cfg, backend='metal', strict_backend=True))
        assert accelerated['compute_backend'] == 'metal'
        assert abs(accelerated['captured'] - result['captured']) < .002 * result['emitted']
        print('Metal STEP trace and CPU flux comparison passed')
