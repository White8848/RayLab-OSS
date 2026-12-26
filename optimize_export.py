"""Save a verified surface variant without touching the open project."""
from pathlib import Path
import shutil
import tempfile

from raylab_ai import project
from step_loader import load_cache, save_cache


def save_variant(parent_dir, cfg, parts, report):
    """Publish a new portable project only after it passes a full read-back."""
    parent = project.checked(parent_dir)
    if not parent.is_dir():
        raise NotADirectoryError(f'请选择已有的保存目录：{parent}')
    # Each lamp needs its own rewritten reference, even if the caller
    # repeats a lamp object when creating an array.
    doc = project.parse(project.encode(cfg))
    doc['cache'] = 'model.npz'
    # Stage on the destination volume. A failed copy, write or validation
    # must not leave a project that looks complete to the user.
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tempfile.mkdtemp(prefix='RayLab-曲面-', dir=tmp))
        files = {}
        for node, key in project.refs(doc):
            if key == 'cache':
                continue
            src = project.checked(project.ROOT / node[key])
            if not src.is_file():
                raise FileNotFoundError(f'找不到工程引用的文件：{src}')
            if src not in files:
                name = f'input-{len(files) + 1}{src.suffix}'
                shutil.copyfile(src, stage / name)
                files[src] = name
            node[key] = files[src]

        save_cache(stage / doc['cache'], parts)
        if report.get('region') == 'contour':
            from contour_io import write_contour
            write_contour(stage / 'contour.csv', report['contour_uv_mm'])
        project.write(stage / 'surface.json', report)
        project.write(stage / 'project.json', doc)
        reopened = project.open_flat(stage / 'project.json', desktop=True)
        project.check(reopened, load_cache(reopened['cache']))
        dest = parent / stage.name
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    return dest / 'project.json'
