"""Optical paths, detector map and traces shared by the Qt workspace."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, FuncFormatter
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

BG = '#ffffff'
MUTED = '#4c6179'
GRID = '#d4dce6'
CYAN = '#1262c5'
GOLD = '#b15c12'
VIEW_BG = '#192939'


def coord(cfg):
    return ((np.arange(cfg['pixels']) + .5) / cfg['pixels'] - .5) * cfg['width']


class Canvas(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(facecolor=BG, dpi=100))
        self.setMinimumSize(90, 60)


def axis_style(ax):
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=2, pad=4)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        axis.label.set_color(MUTED)
        axis.label.set_fontsize(8)
        axis.get_offset_text().set_color(MUTED)


def scaled(x, _pos=None):
    if abs(x) >= 1e6 or 0 < abs(x) < .01:
        return f'{x:.1e}'
    return f'{x:,.4g}' if abs(x) < 1 else f'{x:,.0f}' if abs(x) >= 100 else f'{x:.3g}'


def draw_map(fig, cfg, grid, log, export=False):
    fig.clear()
    # Fixed margins keep the detector square across arbitrary window sizes.
    fig.set_facecolor(BG)
    ax = fig.add_axes([.115, .14, .66, .81] if export else [.105, .146, .72, .794])
    half = cfg['width']/2
    peak = float(grid.max())
    if log and peak > 0:
        low = min(float(grid[grid > 0].min()), peak*.999)
        norm = LogNorm(low, peak)
    else:
        norm = Normalize(0, peak or 1)
    pic = ax.imshow(grid, origin='lower', extent=[-half, half]*2, norm=norm,
                    cmap='inferno', interpolation='nearest')
    axis_style(ax)
    ax.set_facecolor('#050411')
    ax.set_xlabel('X  (mm)', labelpad=2)
    ax.set_ylabel('Y  (mm)', labelpad=3)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    cax = ax.inset_axes([1.045, 0, .037, 1])
    cb = fig.colorbar(pic, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8, length=3, pad=5)
    if not isinstance(norm, LogNorm):
        cb.locator = MaxNLocator(6)
        cb.formatter = FuncFormatter(scaled)
        cb.update_ticks()
    cb.ax.set_title('lx', color=MUTED, fontsize=8, pad=4)
    return ax


def draw_profile(fig, cfg, grid, average):
    fig.clear()
    fig.set_facecolor(BG)
    ax = fig.add_axes([.125, .15, .826, .78])
    axis_style(ax)
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=.6, alpha=.8)
    xy = coord(cfg)
    p = len(xy)
    mid, span = p//2, (2 if average else 0)
    selection = slice(max(0, mid-span-(p%2 == 0)), min(p, mid+span+1))
    x = grid[selection, :].mean(axis=0)
    y = grid[:, selection].mean(axis=1)
    ax.fill_between(xy, x, color=CYAN, alpha=.06)
    ax.plot(xy, x, color=CYAN, lw=1.25)
    ax.plot(xy, y, color=GOLD, lw=1.05, alpha=.88)
    ax.set_xlim(xy[0], xy[-1])
    ax.set_ylim(0, 1.12 * max(float(x.max()), float(y.max())) or 1)
    ax.yaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_formatter(FuncFormatter(scaled))
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.set_xlabel('mm', labelpad=2)
    ax.set_ylabel('lx', labelpad=3)
    return ax


def bounded_lines(paths, bound_lo, bound_hi):
    """Clip only the drawing, leaving traced endpoints and measurements untouched."""
    a, b = paths[:, :-1].reshape(-1, 3), paths[:, 1:].reshape(-1, 3)
    finite = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[finite].astype(float), b[finite].astype(float)
    delta = b - a
    keep = np.all((delta != 0) | ((a >= bound_lo) & (a <= bound_hi)), axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        near = np.where(delta == 0, -np.inf, (bound_lo - a) / delta)
        far = np.where(delta == 0, np.inf, (bound_hi - a) / delta)
    lo = np.maximum(0, np.minimum(near, far).max(axis=1))
    hi = np.minimum(1, np.maximum(near, far).min(axis=1))
    keep &= lo < hi
    return np.stack((a[keep] + delta[keep]*lo[keep, None],
                     a[keep] + delta[keep]*hi[keep, None]), axis=1)


def draw_paths(fig, cfg, result, ray_count=96):
    fig.clear()
    fig.set_facecolor(VIEW_BG)
    ax = fig.add_axes([-.12, -.12, 1.24, 1.24], projection='3d',
                      proj_type='ortho', facecolor=VIEW_BG, computed_zorder=False)
    mesh = np.asarray(result['mesh']).reshape(-1, 3, 3)
    paths = np.asarray(result['paths'])[:ray_count]
    w = cfg['width']/2
    h = cfg['height']
    size = max(w, cfg['source_radius'], float(np.abs(mesh[..., :2]).max()) if mesh.size else 0)
    lo, hi = np.array([-size, -size, 0.]), np.array([size, size, h])
    ax.set_xlim(-size, size)
    ax.set_ylim(-size, size)
    ax.set_zlim(0, h)
    ax.set_box_aspect(hi - lo, zoom=.92)
    ax.set_axis_off()
    ax.view_init(26, -56)
    base = []
    for tick in np.linspace(-size, size, 17):
        base.extend([[[tick, -size, 0], [tick, size, 0]], [[-size, tick, 0], [size, tick, 0]]])
    ax.add_collection3d(Line3DCollection(base, colors='#526b83', lw=.5, alpha=.40, zorder=-1))
    frame = np.array([[-w, -w, h], [w, -w, h], [w, w, h], [-w, w, h]])
    ax.add_collection3d(Poly3DCollection([frame], facecolor='#257fc8', alpha=.19, zorder=0))
    lines = []
    for k in np.linspace(-w, w, 11):
        lines.extend([[[k, -w, h], [k, w, h]], [[-w, k, h], [w, k, h]]])
    ax.add_collection3d(Line3DCollection(lines, colors='#5eadef', lw=.55, alpha=.72, zorder=1))
    ax.plot(*np.vstack((frame, frame[0])).T, lw=.9, color='#8ec9ff', zorder=2)
    ax.plot([0, 0], [0, 0], [0, h], lw=.8, color='#88a7b8', ls='--', zorder=1)
    if len(mesh):
        # Very large STL files are decimated only in this preview.
        faces = mesh[::max(1, int(np.ceil(len(mesh)/3500)))]
        glass = cfg['mode'] == 'glass'
        ax.add_collection3d(Poly3DCollection(faces, facecolor='#59bacb' if glass else '#759fc2',
                                              edgecolor='#83adb9', lw=.18, alpha=.23 if glass else .58, zorder=3))
    if ray_count and len(paths) and paths.ndim == 3:
        segments = bounded_lines(paths, lo, hi)
        if len(segments):
            ax.add_collection3d(Line3DCollection(segments, colors='#ffca66', linewidth=.96,
                                                alpha=min(.91, 6.5/np.sqrt(len(paths))), zorder=4))
    a = np.linspace(0, 2*np.pi, 64)
    r = cfg['source_radius']
    ax.plot(r*np.cos(a), r*np.sin(a), np.zeros_like(a), color='#fff3cd', lw=1.8, zorder=5)
    ax.scatter([0], [0], [0], s=12, color='#fff0bf', zorder=6)
    for end, name, color in [((size,0,0),'X','#fa9188'), ((0,size,0),'Y','#8fdeb1'),
                             ((0,0,h),'Z','#8dc5ff')]:
        ax.plot(*np.array([[0,0,0], end]).T, color=color, lw=.9, alpha=.75, zorder=5)
        ax.text(*end, '  '+name, color=color, fontsize=9, weight='bold', zorder=7)
    fig.text(.025, .946, 'ORTHO    /    mm', color='#aac2db', fontsize=8, weight='medium')
    fig.text(.975, .946, f"Z  {h:g} mm     |     {2*w:g} × {2*w:g} mm",
             ha='right', color='#aac2db', fontsize=8)
    fig.text(.025, .047, f"{len(mesh):,} triangles", color='#9bb4cd', fontsize=8)
    return ax
