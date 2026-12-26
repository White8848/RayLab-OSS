"""Exercise the Windows installer and its private runtime in a disposable directory."""
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def check_native(app):
    native = app / 'native'
    modules = {
        'cuda.ptx': [b'led'],
        'optix.ptx': [b'__raygen__led', b'__closesthit__triangle', b'__miss__empty'],
        'assembly_cuda.ptx': [b'led_queue_v4'],
        'assembly.ptx': [b'__raygen__led_v4', b'__closesthit__triangle', b'__miss__empty'],
    }
    for name, entries in modules.items():
        code = (native / name).read_bytes()
        for entry in entries:
            assert re.search(rb'\.entry\s+' + entry + rb'\s*\(', code), (name, entry)
        if name == 'assembly.ptx':
            assert b'params[560]' in code
    bridge = ctypes.CDLL(str(native / 'rayoptix.dll'))
    for symbol in ('rl_create', 'rl_gas', 'rl_launch', 'rl_close'):
        getattr(bridge, symbol)
    print('Checked CUDA and OptiX entry points and loaded the bridge. No GPU dispatch.', flush=True)


def check_receivers():
    import numpy as np
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from PyQt5.QtWidgets import QApplication
    import assembly
    from assembly_plot import Viewport
    from surface_receiver import cell_areas
    from transport_config import set_incident_faces

    gui = QApplication([])
    assert gui.platformName() == 'offscreen'
    cylinder = gp_Ax2(gp_Pnt(-2., -1.5, 0.), gp_Dir(0., 1., 0.))
    incline = gp_Ax2(gp_Pnt(1., -1.5, -.6), gp_Dir(-.6, 0., .8), gp_Dir(.8, 0., .6))
    writer = STEPControl_Writer()
    for solid in (BRepPrimAPI_MakeCylinder(cylinder, 1., 3.), BRepPrimAPI_MakeBox(incline, 2., 3., .2)):
        assert writer.Transfer(solid.Shape(), STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write('receivers.step') == IFSelect_RetDone
    cfg = assembly.import_project('receivers.step')
    parts = assembly.get_parts(cfg)
    assert len(parts) == 2
    cfg.update(backend='cpu', strict_backend=True, cpu_threads=2, rays=30000, pixels=31,
               axis='-Z', source=[0., 0., 6.], detector=[0., 0., -2.], width=8., roi=3.)
    faces = []
    expected = []
    for i, part in enumerate(parts):
        # Select the face with the largest positive Z projection, independent of CAD numbering.
        a, b, c = part['mesh'].transpose(1, 0, 2)
        ids = part['face_ids']
        nz = np.cross(b-a, c-a)[:, 2]
        fid = max(np.unique(ids), key=lambda k: np.maximum(nz[ids == k], 0.).sum())
        faces.append(dict(part=i, id=int(fid)))
        expected.append(6. * np.pi if part['bbox'][1, 0] < 0 else 6.)
    set_incident_faces(cfg, faces)
    result = assembly.simulate(cfg)
    assert result['compute_backend'] == 'cpu'
    for j, surface in enumerate(result['incident_surfaces']):
        area = cell_areas(surface)
        assert np.isclose(area.sum(), expected[j], rtol=.002)
        flux = area @ result['incident_grids'][j].ravel() * 1.e-6
        assert flux > 0 and np.isclose(flux, result['incident_fluxes'][j])
    view = Viewport()
    view.resize(640, 400)
    view.model(cfg, parts, result)
    view.clip_axis = -1
    view.orient('front')
    view.set_receiver_layer('incident')
    view._render_mesh()
    samples = view._samples[view._samples >= 0]
    assert set(samples // cfg['pixels']**2) == {0, 1}
    view.close()
    print('STEP import, CPU trace, surface areas, flux and two offscreen overlays passed.', flush=True)


def check_installer(setup):
    with tempfile.TemporaryDirectory(prefix='raylab-') as folder:
        root = Path(folder).resolve()
        app = root / 'RayLab Beta'
        env = dict(os.environ, RAYLAB_USER_DIR=str(root), QT_QPA_PLATFORM='offscreen',
                   NUMBA_CACHE_DIR=str(root / 'work/numba'), MPLCONFIGDIR=str(root / 'work/mpl'))

        def run(command):
            subprocess.run(command, cwd=root, env=env, check=True, timeout=240)

        # NSIS requires the absolute destination last, without quotes even for spaces.
        run(f'"{setup}" /S /TESTMODE /D={app}')
        marker = app / '.raylab-testmode'
        source = Path(__file__).with_name('setup.nsi').read_text('utf-8-sig')
        version = re.search(r'^!define VERSION "([^"]+)"$', source, re.MULTILINE).group(1)
        assert marker.read_bytes() == version.encode('ascii')
        for name in ('LICENSE', 'THIRD_PARTY.md'):
            assert (app / name).read_bytes() == (Path(__file__).resolve().parents[1] / name).read_bytes()
        project = app / 'my-design.json'
        project.write_bytes(b'{"user_data": true}')
        try:
            run([app / 'RayLab.exe', '--self-test'])
        except subprocess.CalledProcessError:
            log = root / 'work/startup-error.log'
            if log.exists():
                print(log.read_text('utf8'))
            raise
        report = json.loads((root / 'work/startup.json').read_text('utf8'))
        assert report['empty_workspace'] and all(report.values()), report
        print(f'Installed {version} and launched RayLab.exe offscreen.', flush=True)
        run([app / 'runtime/python.exe', '-I', '-B', '-X', 'utf8', Path(__file__).resolve(), '--installed', app])
        # Run a copy synchronously to avoid a race with the self-deleting NSIS uninstaller.
        uninstall = shutil.copyfile(app / 'Uninstall.exe', root / 'remove.exe')
        run(f'"{uninstall}" /S _?={app}')
        assert project.read_bytes() == b'{"user_data": true}'
        assert [p for p in app.rglob('*') if p.is_file()] == [project]
        print('Uninstall removed packaged files and preserved the user project.')


if __name__ == '__main__':
    if sys.platform != 'win32' or not __debug__:
        sys.exit('Use Windows x64 Python without -O.')
    if len(sys.argv) == 3 and sys.argv[1] == '--installed':
        app = Path(sys.argv[2])
        assert Path(sys.executable).resolve() == app / 'runtime/python.exe'
        import assembly
        assert Path(assembly.__file__).resolve() == app / 'assembly.py'
        check_native(app)
        plugins = app / 'runtime/Lib/site-packages/PyQt5/Qt5/plugins'
        os.environ['QT_PLUGIN_PATH'] = str(plugins)
        os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(plugins / 'platforms')
        check_receivers()
    elif len(sys.argv) == 2:
        check_installer(Path(sys.argv[1]).resolve(strict=True))
    else:
        sys.exit('Usage: python packaging/windows_check.py INSTALLER.exe')
