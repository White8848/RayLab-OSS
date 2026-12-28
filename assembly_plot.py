"""Engineering viewport and detector plots. Display cuts never change traced solids."""
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
from numba import njit
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W, sip
from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from desktop_ui import MACOS, TEXT_FONT
from light_sources import source_basis
from transport_config import incident_faces, surface_cell

from studio_plot import BG, VIEW_BG, MUTED, GRID, CYAN, GOLD, axis_style, coord, scaled, bounded_lines

Qt = C.Qt
CHANNELS = ('#ff656c', '#5ae79d', '#669fff')
HEAT_COLORS = ('#102641', '#164d84', '#137bc0', '#29b0c4', '#8fdbad',
               '#f6e873', '#ffaf42', '#ee5b26', '#a61e1a')


def axes_of(cfg):
    return 'XYZ'.replace(cfg['axis'][-1], '')


def incident_index(mode):
    if mode == 'incident':
        return 0
    if mode.startswith('incident:'):
        return int(mode.split(':')[1])
    return None


def field(result, mode):
    index = incident_index(mode)
    if index is not None:
        surfaces = result.get('incident_surfaces')
        if surfaces and surfaces[index] is not None:
            raise ValueError('表面照度按三维面元排列，请在模型上查看或导出面元数据。')
        if 'incident_grids' in result:
            return result['incident_grids'][index], 'lx'
        if 'incident_grid' not in result:
            raise ValueError('请先设置界面入射接收面并重新追迹')
        return np.asarray(result['incident_grid']), 'lx'
    if mode == 'luminance':
        return np.asarray(result['luminance']), 'cd/m²'
    if mode.startswith('L-'):
        return np.asarray(result['rgb_luminance']['RGB'.index(mode[-1])]), 'cd/m²'
    if mode in ('R', 'G', 'B'):
        return np.asarray(result['rgb']['RGB'.index(mode)]), 'lx'
    return np.asarray(result['grid']), 'lx'


def _heat_scale(values, log):
    """Use the same normalization and palette for the 2D plot and CAD faces."""
    high = float(values.max())
    low = float(values.min(where=values > 0, initial=high)) if log and high else 0.
    norm = LogNorm(low, high) if 0 < low < high else Normalize(0, high or 1)
    palette = LinearSegmentedColormap.from_list('raylab', HEAT_COLORS, N=513)
    palette.set_bad(palette(0.))
    return norm, palette


def draw_map(figure, cfg, result, mode, log=False, circle=True, export=False):
    from matplotlib import patheffects
    from matplotlib.ticker import AutoMinorLocator, FixedLocator
    from matplotlib.transforms import Bbox

    figure.clear()
    figure.set_facecolor(BG)
    xy = axes_of(cfg)
    grid, unit = field(result, mode)
    half = cfg['width']/2
    index = incident_index(mode)
    norm, palette = _heat_scale(result.get('incident_grids', grid) if index is not None else grid, log)
    low, high = norm.vmin, norm.vmax
    if mode in ('R', 'G', 'B') or mode.startswith('L-'):
        color = CHANNELS['RGB'.index(mode[-1])]
        palette = LinearSegmentedColormap.from_list('channel', ['#080b18', color, '#fcfff5'])
    palette.set_bad(palette(0.))
    ax = figure.add_axes([.1, .1, .7, .8])
    axis_style(ax)
    ax.set_facecolor(palette(0.))
    im = ax.imshow(grid, origin='lower', extent=[-half, half]*2, cmap=palette,
                   norm=norm, interpolation='nearest', rasterized=True)
    # A narrow contrast stroke keeps the aperture visible on hot and cold cells.
    rim = [patheffects.withStroke(linewidth=1.85, foreground='#0b2035', alpha=.82)]
    if circle and cfg.get('roi_mode') == 'face' and 'roi_mask' in result:
        mask = np.asarray(result['roi_mask'], dtype=float)
        if mask.min() != mask.max():
            edge = ax.contour(coord(cfg), coord(cfg), mask, levels=[.5], colors=['#ffffff'],
                              linewidths=.95, linestyles='--')
            edge.set_path_effects(rim)
    elif circle:
        ax.add_patch(Circle((0, 0), cfg['roi'], fc='none', ec='white', lw=.95,
                            ls='--', path_effects=rim))
    for spine in ax.spines.values():
        spine.set_color('#344e6b')
        spine.set_linewidth(.58)
    ax.tick_params(colors=MUTED, labelsize=8.4, pad=3, length=3, width=.72)
    ax.tick_params(which='minor', length=1.7, width=.5, colors='#7f92a8')
    for axis, letter in zip([ax.xaxis, ax.yaxis], xy):
        axis.set_major_locator(MaxNLocator('auto', steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
        axis.set_minor_locator(AutoMinorLocator())
        axis.set_label_text(f'{letter}   (mm)', color='#2e485f', size=8.8)
        axis.labelpad = 3
    cax = figure.add_axes([.84, .1, .03, .8])
    cb = figure.colorbar(im, cax=cax)
    cb.outline.set_linewidth(.42)
    cb.outline.set_edgecolor('#bdcad7')
    cax.tick_params(colors=MUTED, labelsize=8.3, length=3, width=.65, pad=4)
    cax.tick_params(which='minor', colors='#75899e', length=1.6, width=.5)
    if not isinstance(norm, LogNorm):
        cb.locator = MaxNLocator(6, steps=[1, 2, 2.5, 5, 10])
        cb.formatter = FuncFormatter(scaled)
        cb.update_ticks()
    elif high/low < 12:
        cb.locator = FixedLocator(np.geomspace(low, high, 5))
        cb.formatter = FuncFormatter(scaled)
        cb.update_ticks()
    cax.set_title(unit, loc='left', size=8.6, color='#304963', pad=6)

    def locate(which, _renderer):
        # Resolve the map and bar as a single group on every canvas draw.
        # Point-based margins preserve legibility after resizing or DPI changes.
        w, h = figure.get_size_inches()*72
        footer, header = (39., 70.) if export else (33., 20.)
        gap = min(16., max(10., .038*h))
        bar = min(15., max(8., .036*h))
        size = max(1., min(h-footer-header, w-102.-gap-bar))
        x = .5*(w-size-gap-bar)-2.
        y = footer+.5*(h-header-footer-size)
        if which is cax:
            return Bbox.from_bounds((x+size+gap)/w, y/h, bar/w, size/h)
        return Bbox.from_bounds(x/w, y/h, size/w, size/h)

    ax.set_axes_locator(locate)
    cax.set_axes_locator(locate)
    if export:
        from matplotlib.font_manager import fontManager
        from camera_model import measurement_name
        setup = measurement_name(cfg)
        actual_rays = result.get('convergence',{}).get('rays_per_channel',cfg['rays'])
        candidates = ('PingFang SC', 'Heiti SC', 'Songti SC', 'Hiragino Sans GB', 'Noto Sans CJK SC') if MACOS else (
            'Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC')
        available = {item.name for item in fontManager.ttflist}
        cn = next((q for q in candidates if q in available), None)
        if cn:
            quantity = ('相机亮度' if cfg.get('camera', {}).get('enabled') else '正面亮度') if unit == 'cd/m²' else '接收照度'
            roi = f"评价区半径 {cfg['roi']:g} mm"
            summary = (f"光轴 {cfg['axis']}     {roi}     {setup}     "
                       f"每色 {actual_rays:,} 条光线     材料参数未经实测标定")
        else:
            quantity = 'Luminance' if unit == 'cd/m²' else 'Illuminance'
            roi = f"ROI radius {cfg['roi']:g} mm"
            setup = setup.replace('观察半角', 'Half-angle').replace('相机', 'Camera')
            summary = (f"Axis {cfg['axis']}    {roi}    {setup}    "
                       f"{actual_rays:,} rays/channel    Uncalibrated materials")
        if cfg.get('roi_mode') == 'face':
            from assembly import face_label
            summary = summary.replace(roi, face_label(cfg, english=not cn), 1)
        if index is not None or mode == 'total':
            quantity = (('界面入射照度' if index is not None else '出射屏照度') if cn else
                        ('Incident illuminance' if index is not None else 'Screen illuminance'))
            if index is not None:
                face = incident_faces(cfg)[index]
                quantity += f"  ·  {face['part']} / {face['id']}"
            summary=summary.replace(setup,'全角' if cn else 'All angles')
        channel = 'Σ' if index is not None or mode in ('total','luminance') else mode[-1]
        figure.text(.07, .935, f'{channel}   {quantity}   /   {unit}', color='#1d3048',
                    size=13, weight='bold', family=cn or 'DejaVu Sans')
        figure.text(.07, .894, summary, size=8, color=MUTED, family=cn or 'DejaVu Sans')
    return ax


def profile_data(cfg, grid, method):
    xy = coord(cfg)
    if method == 'radial':
        n = len(xy)
        idx = np.floor(np.hypot(xy[:, None], xy[None, :]) / (cfg['width']/n)).astype(np.int32)
        # Include only full rings inscribed in the square.
        bins = max(1, n//2)
        count = np.bincount(idx.ravel())[:bins]
        y = np.bincount(idx.ravel(), weights=grid.ravel())[:bins] / np.maximum(count, 1)
        return (np.arange(bins)+.5)*(cfg['width']/n), y, None
    mid = len(xy)//2
    spread = 2 if method == 'smooth' else 0
    centre = slice(max(0, mid-spread-int(len(xy)%2 == 0)), mid+1+spread)
    return xy, grid[centre, :].mean(axis=0), grid[:, centre].mean(axis=1)


def draw_profile(figure, cfg, result, mode, method):
    from matplotlib.ticker import AutoMinorLocator
    from matplotlib.transforms import Bbox

    figure.clear()
    figure.set_facecolor(BG)
    grid, unit = field(result, mode)
    x, first, second = profile_data(cfg, grid, method)
    ax = figure.add_axes([.1, .1, .85, .85])
    axis_style(ax)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=.65, alpha=.85)
    ax.tick_params(labelsize=8.4, length=3., width=.72, pad=4)
    ax.tick_params(which='minor', length=1.8, width=.5, colors='#8296ac')
    for name, spine in ax.spines.items():
        spine.set_linewidth(.7)
        spine.set_color('#899caf' if name in ('bottom', 'left') else '#d3dee9')
    roi = cfg['roi']
    ax.fill_between(x, first, color=CYAN, alpha=.075 if second is None else .05, lw=0)
    if second is not None:
        ax.plot(x, second, color=GOLD, lw=1.35, solid_joinstyle='round')
    ax.plot(x, first, color=CYAN, lw=1.65 if second is None else 1.4, solid_joinstyle='round')
    for r in (-roi, roi):
        if cfg.get('roi_mode') != 'face' and min(x) < r < max(x):
            ax.axvline(r, color='#657b94', ls=(0, (4, 3)), lw=.8)
    top = max(first.max(), 0 if second is None else second.max())
    if len(x) == 1:
        ax.plot(x, first, 'o', color=CYAN, markersize=4)
    ax.set_xlim(0 if method == 'radial' else -cfg['width']/2, cfg['width']/2)
    ax.set_ylim(0, 1.075*top if top else 1)
    ax.set_xlabel('r   (mm)' if method == 'radial' else 'mm', labelpad=3, color='#2e485f', size=8.8)
    ax.set_ylabel(unit, labelpad=5, color='#2e485f', size=8.8)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator('auto', steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
        axis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(scaled))

    def locate(_ax, _renderer):
        w, h = figure.get_size_inches()*72
        left = 61. if top >= 1e5 or (0 < top < .1) else 54.
        bottom = 35.
        return Bbox.from_bounds(left/w, bottom/h, max(1., w-left-20.)/w, max(1., h-bottom-13.)/h)

    ax.set_axes_locator(locate)


@njit(cache=True, nogil=True)
def _geometry(triangles, ids, axes, origins, palette, visible, cut_axis,
              cut, scale, h, w, cx, cy, barycentric, ss, bounds, focus):
    """Orthographic z buffer for the closed, outward-oriented CAD solids."""
    depth = np.full((h, w), -1.e30, np.float32)
    parts = np.full((h, w), -1, np.int32)
    triangle_at = np.full((h, w), -1, np.int32)
    rgba = np.zeros((h, w, 4), np.uint8)
    facing = np.empty(len(triangles), np.float32)
    verts = np.empty((3, 3), np.float64)
    eps = 1e-7
    stretch = 1. + 3.*eps
    left, top, right, bottom = w, h, 0, 0
    for i in range(len(triangles)):
        p = ids[i]
        # A receiver inspection temporarily isolates even an occluded or
        # hidden face. Preserve the original triangle IDs for probes and picks.
        if not (focus[i] if focus.size else visible[p]):
            continue
        t = triangles[i]
        crosses_cut = False
        if cut_axis >= 0:
            a, b, c = t[0, cut_axis], t[1, cut_axis], t[2, cut_axis]
            if min(a, b, c) > cut:
                continue
            # A face lying on the cut must survive in its entirety.
            crosses_cut = max(a, b, c) > cut
        for j in range(3):
            x, y, z = t[j, 0] - origins[0], t[j, 1] - origins[1], t[j, 2] - origins[2]
            for k in range(3):
                verts[j, k] = x*axes[k, 0] + y*axes[k, 1] + z*axes[k, 2]
        x0, y0, z0 = verts[0, 0], verts[0, 1], verts[0, 2]
        ux, uy, uz = verts[1, 0]-x0, verts[1, 1]-y0, verts[1, 2]-z0
        vx, vy, vz = verts[2, 0]-x0, verts[2, 1]-y0, verts[2, 2]-z0
        nx, ny, nz = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
        if abs(nz) < 1.e-16:
            continue
        x0, y0 = cx + scale*x0, cy - scale*y0
        ux, uy, vx, vy = scale*ux, -scale*uy, scale*vx, -scale*vy
        x_min = max(0, int(math.ceil(x0 + min(0., ux, vx))))
        x_max = min(w-1, int(math.floor(x0 + max(0., ux, vx))))
        y_min = max(0, int(math.ceil(y0 + min(0., uy, vy))))
        y_max = min(h-1, int(math.floor(y0 + max(0., uy, vy))))
        if x_max < x_min or y_max < y_min:
            continue
        left, top = min(left, x_min), min(top, y_min)
        right, bottom = max(right, x_max+1), max(bottom, y_max+1)
        length = math.sqrt(nx*nx+ny*ny+nz*nz)
        if nz < 0:
            length = -length
        # Use face lighting only, so a flat part stays uniform as it moves.
        x, y, z = nx/length, ny/length, nz/length
        facing[i] = z
        key = max(0., -.46*x+.69*y+.55*z)
        fill = max(0., .82*x+.30*y+.47*z)
        rim = (1.-z)**4
        gloss = max(0., -.33*x+.49*y+.805*z)**32
        strip = max(0., .70*x+.25*y+.667*z)**48
        bright = .595 + .34*key + .21*fill + .085*y + .08*rim
        highlight = 29*gloss+23*strip+10*rim
        cool = max(0., 1.-bright)
        r = min(255, int(bright*palette[p, 0] + highlight))
        g = min(255, int(bright*palette[p, 1] + highlight + 11*cool))
        b = min(255, int(bright*palette[p, 2] + highlight + 26*cool))
        # For a camera-facing cut, the first *retained* polygon is a back
        # face precisely when the cut lies inside a solid. Mark it until the
        # depth test is complete, then shade the section instead of the back.
        section = cut_axis >= 0 and axes[2, cut_axis] > 1e-6 and nz < 0.
        det = -1/(nz*scale*scale)
        # Long, narrow CAD facets can cover a large box but very few pixels.
        # Bound each scanline using the triangle expanded by the barycentric
        # tolerance. The original inside and depth tests remain authoritative.
        wide = x_max - x_min > 4 and y_max > y_min
        if wide:
            ax, ay = x0 - eps*(ux+vx), y0 - eps*(uy+vy)
            bx, by = ax + stretch*ux, ay + stretch*uy
            dx, dy = ax + stretch*vx, ay + stretch*vy
            if by < ay:
                ax, ay, bx, by = bx, by, ax, ay
            if dy < by:
                bx, by, dx, dy = dx, dy, bx, by
            if by < ay:
                ax, ay, bx, by = bx, by, ax, ay
            ad = (dx-ax)/(dy-ay)
            ab = (bx-ax)/(by-ay) if by > ay else 0.
            bd = (dx-bx)/(dy-by) if dy > by else 0.
        for py in range(y_min, y_max+1):
            first, last = x_min, x_max
            if wide:
                xa = ax + (py-ay)*ad
                xb = ax + (py-ay)*ab if py < by or by == dy else bx + (py-by)*bd
                # The triangle is already expanded. Round inwards, allowing
                # for floating-point error at an integer intersection.
                first = max(first, math.ceil(min(xa, xb)-1e-8))
                last = min(last, math.floor(max(xa, xb)+1e-8))
            for px in range(first, last+1):
                u = ((px-x0)*vy-(py-y0)*vx)*det
                v = ((py-y0)*ux-(px-x0)*uy)*det
                if u < -eps or v < -eps or u+v > 1.+eps:
                    continue
                # Compare at the buffer's precision. Otherwise rounding can
                # make coincident faces trade places from pixel to pixel.
                zz = np.float32(z0 + u*uz + v*vz)
                if zz <= depth[py, px]:
                    continue
                if crosses_cut:
                    pos = t[0, cut_axis]*(1.-u-v) + t[1, cut_axis]*u + t[2, cut_axis]*v
                    if pos > cut:
                        continue
                depth[py, px] = zz
                parts[py, px] = p
                # The cut fill is a display aid, never a selectable CAD surface.
                triangle_at[py, px] = -1 if section else i
                # Keep the exact winning triangle's interpolation coordinates.
                # Only surface illuminance needs this extra buffer.
                if barycentric is not None and barycentric.size:
                    barycentric[py, px, 0] = u
                    barycentric[py, px, 1] = v
                rgba[py, px, 0] = r
                rgba[py, px, 1] = g
                rgba[py, px, 2] = b
                rgba[py, px, 3] = 255
    # Limit the post-processing and Qt compositing to the projected solids.
    bounds[0], bounds[1], bounds[2], bounds[3] = left, top, right, bottom
    # Keep strokes and section hatching at the same logical size while orbiting.
    line = max(1, round(ss))
    if cut_axis >= 0 and axes[2, cut_axis] > 1e-6:
        pitch = round(9*ss)
        for py in range(top, bottom):
            for px in range(left, right):
                pid = parts[py, px]
                if pid < 0 or triangle_at[py, px] >= 0:
                    continue
                depth[py, px] = (cut-origins[cut_axis] -
                    ((px-cx)*axes[0,cut_axis] - (py-cy)*axes[1,cut_axis])/scale)/axes[2,cut_axis]
                shade = .66 if (px+py) % pitch < line else 1.02
                for c in range(3):
                    rgba[py, px, c] = min(255, int(palette[pid,c]*shade+9))
    return (rgba, parts, triangle_at, depth), facing


@njit(cache=True, nogil=True)
def _paint_edges(rgba, parts, triangle_at, depth, facing, marked, selected, face_ids, scale, line,
                 left, top, right, bottom):
    h, w = parts.shape
    for py in range(max(1, top), min(h-1, bottom)):
        for px in range(max(1, left), min(w-1, right)):
            pid = parts[py, px]
            if pid < 0:
                continue
            tri = triangle_at[py, px]
            pad = min(line, py, px, w-px-1, h-py-1)
            if (tri >= 0 and not marked[tri] and
                    tri == triangle_at[py, px-pad] == triangle_at[py, px+pad] ==
                    triangle_at[py-pad, px] == triangle_at[py+pad, px]):
                continue
            edge = contour = False
            for ox,oy in ((-pad,0),(pad,0),(0,-pad),(0,pad)):
                if parts[py+oy,px+ox] != pid:
                    edge = True
                    break
                other = triangle_at[py+oy,px+ox]
                if other == tri:
                    continue
                # Stroke a cut or a CAD boundary on one side only.
                if tri < 0:
                    contour = True
                elif other >= 0:
                    if (face_ids is not None and face_ids[tri] >= 0 and face_ids[other] >= 0
                            and face_ids[tri] != face_ids[other]):
                        contour |= face_ids[tri] < face_ids[other]
                    else:
                        # At grazing angles a continuous plane can span many
                        # depth units per pixel. Project the gap onto the more
                        # oblique normal before treating it as an occlusion.
                        dz = (depth[py, px] - depth[py+oy, px+ox])*scale
                        contour |= dz * min(facing[tri], facing[other]) > 6*pad
            if edge and pid == selected:
                rgba[py,px,0], rgba[py,px,1], rgba[py,px,2] = 12, 109, 222
            elif edge or contour:
                for k in range(3):
                    rgba[py,px,k] = int(.21*rgba[py,px,k]+.79*(31+13*k))
            if tri >= 0 and marked[tri]:
                for ox,oy in ((-pad,0),(pad,0),(0,-pad),(0,pad)):
                    other = triangle_at[py+oy,px+ox]
                    # Highlight the CAD boundary even when both faces are selected.
                    if edge or contour or other < 0 or not marked[other]:
                        rgba[py,px,0], rgba[py,px,1], rgba[py,px,2] = 255, 237, 148
                        break
                else:
                    rgba[py,px,0] = 186 + int(.27*rgba[py,px,0])
                    rgba[py,px,1] = 105 + int(.27*rgba[py,px,1])
                    rgba[py,px,2] = 12 + int(.20*rgba[py,px,2])


_VIEW_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix='RayLab-view')


def _paint_strips(paint, args, bounds):
    """Read completed depth and ID buffers, writing disjoint rows of the image."""
    left, top, right, bottom = map(int, bounds)
    if right <= left or bottom <= top:
        return []
    if (right-left)*(bottom-top) <= 150_000:
        return [paint(*args, left, top, right, bottom)]

    def strip(y):
        return paint(*args, left, y, right, min(bottom, y+64))

    # Complete all writes before the next pass, even if a receiver was
    # already found in the first strip.
    return list(_VIEW_POOL.map(strip, range(top, bottom, 64)))


def _raster(triangles, ids, axes, origins, palette, visible, selected, cut_axis,
            cut, scale, h, w, cx, cy, marked, barycentric=None, face_ids=None, ss=1., bounds=None,
            focus=None):
    if bounds is None:
        bounds = np.empty(4, np.int32)
    if focus is None:
        # Use the same compiled signature for warm-up, assembly and single-face views.
        focus = np.empty(0, np.bool_)
    frame, facing = _geometry(triangles, ids, axes, origins, palette, visible, cut_axis,
                              cut, scale, h, w, cx, cy, barycentric, ss, bounds, focus)
    args = (*frame, facing, marked, selected, face_ids, scale, max(1, round(ss)))
    _paint_strips(_paint_edges, args, bounds)
    return frame


_surface_cell = njit(inline='always')(surface_cell)
_NO_BARYCENTRIC = np.empty((0, 0, 2), np.float32)


@njit(cache=True, nogil=True)
def _paint_receiver_rows(rgba, triangle_at, depth, marked, tags, colors, uv, n, barycentric,
                         cells, cuts, samples, left, top, right, bottom):
    shown = False
    for y in range(top, bottom):
        for x in range(left, right):
            tri = triangle_at[y, x]
            if tri < 0 or tags[tri] == -1:
                continue
            k = tags[tri]
            if k < -1:
                # Surface cells have their own coordinates, independent of the
                # optical axis, detector bounds and other layers along a ray.
                index = -2-k
                b, c = barycentric[y, x, 0], barycentric[y, x, 1]
                k = _surface_cell(1.-b-c, b, c, cells[index, 0], cells[index, 1], cuts, cells[index, 2])
            elif n:
                z = depth[y, x]
                u = uv[0, 0]*x + uv[0, 1]*y + uv[0, 2]*z + uv[0, 3]
                v = uv[1, 0]*x + uv[1, 1]*y + uv[1, 2]*z + uv[1, 3]
                if not (0 <= u < n and 0 <= v < n):
                    continue
                # Each face owns a separate plane even where two projections overlap.
                k = (k*n + int(v))*n + int(u)
            shown = True
            samples[y, x] = k
            if not marked[tri]:
                for c in range(3):
                    rgba[y, x, c] = colors[k, c]
    return shown


def _paint_receivers(rgba, triangle_at, depth, marked, tags, colors, uv, n, barycentric, cells, cuts, bounds):
    """Keep full-resolution surface lookups independent across disjoint rows."""
    samples = np.full(triangle_at.shape, -1, np.int32)
    args = (rgba, triangle_at, depth, marked, tags, colors, uv, n, barycentric, cells, cuts, samples)
    return samples, any(_paint_strips(_paint_receiver_rows, args, bounds))


def warm_view():
    """Compile on a worker so starting the preview does not freeze the event loop."""
    # Cover one pixel so the edge pass is compiled too.
    mesh = np.array([[[0, 0, 0], [1, 0, 0], [0, -1, 0]]], np.float32)
    rgba, _, tri, depth = _raster(mesh, np.zeros(1, np.int32),
            np.eye(3), np.zeros(3), np.zeros((1, 3), np.uint8), np.ones(1, np.bool_),
            0, 2, 0., 1., 1, 1, 0., 0., np.zeros(1, np.bool_), _NO_BARYCENTRIC,
            np.zeros(1, np.int32), 1., np.empty(4, np.int32))
    _paint_receivers(rgba, tri, depth, np.zeros(1, np.bool_), np.zeros(1, np.int32),
                     np.zeros((1, 3), np.uint8), np.zeros((2, 4)), 0,
                     _NO_BARYCENTRIC, np.empty((0, 3), np.int32), np.empty(0, np.uint8), (0, 0, 1, 1))


def view_axes(azimuth, elevation):
    a, e = map(math.radians, (azimuth, elevation))
    sa, ca, se, ce = math.sin(a), math.cos(a), math.sin(e), math.cos(e)
    return np.array([[ca, 0, -sa], [-sa*se, ce, -ca*se], [sa*ce, se, ca*ce]])


def part_color(material, index):
    if material['kind'] == 'ignore':
        return (94, 110, 130)
    if 'led' in material['name'].lower() or '灯珠' in material['name']:
        return (255, 202, 112)
    if material['kind'] == 'glass':
        return (128, 211, 255)
    return [(126, 157, 192), (153, 183, 217), (89, 140, 135),
            (190, 168, 128), (167, 187, 202)][index % 5]


class ReceiverLayer:
    """One solved field. Pixel samples index either the grid or a list of face totals."""
    def __init__(self, cfg, parts, offsets, result, mode, log):
        from transport_config import face_indices

        self.mode, self.log = mode, log
        self.n = 0
        if mode == 'incident':
            self.faces = incident_faces(cfg)
            grids = np.asarray(result['incident_grids'] if 'incident_grids' in result
                               else [result['incident_grid']])
            self.n = grids.shape[-1]
            if grids.shape != (len(self.faces), self.n, self.n):
                raise ValueError('入射照度网格与接收面数量不匹配')
            self.values = grids.ravel()
            self.xy = ['XYZ'.index(a) for a in axes_of(cfg)]
            self.center = np.asarray(cfg['detector'])[self.xy]
            self.width = cfg['width']
            self.title, self.unit = '入射照度', 'lx'
        else:
            self.faces = cfg['watch_faces']
            totals = result['receiver_' + mode]
            self.values = np.array([totals[f['name']] for f in self.faces])
            self.title = '整面光通量' if mode == 'flux' else '整面吸收量'
            self.unit = 'lm'
        # Non-negative tags select a screen grid or a face total. Tags <= -2
        # index a compact table for the triangulated surfaces only. The solver
        # stores part-local triangle IDs, so ignored parts still shift offsets.
        self.tags = np.full(offsets[-1], -1, np.int32)
        surfaces = result.get('incident_surfaces') if mode == 'incident' else None
        if surfaces is None:
            surfaces = [None]*len(self.faces)
        self.cells = np.empty((sum(len(s['triangles']) for s in surfaces if s is not None), 3), np.int32)
        self.cuts = np.empty(sum(len(s['cuts']) for s in surfaces if s is not None), np.uint8)
        first = node = 0
        for k, face in enumerate(self.faces):
            surface = surfaces[k]
            if surface is None:
                part, local = face_indices(parts, face)
                self.tags[offsets[part] + local] = k
                continue
            local = surface['triangles']
            end = first + len(local)
            self.tags[offsets[face['part']] + local] = -2 - np.arange(first, end, dtype=np.int32)
            self.cells[first:end, 0] = k*self.n*self.n + surface['starts']
            self.cells[first:end, 1] = surface['counts']
            # Every binary tree with m leaves has m-1 internal cuts.
            self.cells[first:end, 2] = node + surface['starts'] - np.arange(len(local), dtype=np.int32)
            last = node + len(surface['cuts'])
            self.cuts[node:last] = surface['cuts']
            first, node = end, last
        norm, palette = _heat_scale(self.values, log)
        # Share one physical scale across all faces. Bound temporary colormap
        # allocations even when a project uses the maximum combined resolution.
        self.colors = np.empty((len(self.values), 3), np.uint8)
        for start in range(0, len(self.values), 1 << 20):
            block = slice(start, start + (1 << 20))
            self.colors[block] = palette(norm(self.values[block]), bytes=True)[:, :3]
        self.ticks = norm.inverse(np.linspace(0., 1., 5)) if self.values.any() else None
        if isinstance(norm, LogNorm):
            self.title += ' · 对数'

    def project(self, axes, origin, scale, middle):
        uv = np.zeros((2, 4))
        if self.n:
            # Invert the orthographic camera into the solver's two positive
            # transverse axes. The sign of the optical axis only gates hits.
            uv[:, :3] = axes[:, self.xy].T * [1./scale, -1./scale, 1.]
            uv[:, 3] = origin[self.xy] - self.center + .5*self.width - uv[:, :2] @ middle
            uv *= self.n / self.width
        return uv


class Viewport(W.QWidget):
    """Interactive, depth-tested CAD preview independent from the ray solver."""
    picked = C.pyqtSignal(int)
    facePicked = C.pyqtSignal(int, int)
    receiverPicked = C.pyqtSignal(int, int)
    contextRequested = C.pyqtSignal(int, int, C.QPoint)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.setMinimumSize(100, 90)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setMouseTracking(True)
        self.setCursor(Qt.OpenHandCursor)
        self.triangles = self.result = self.hit = None
        self.tri_hit = self._marked = self._face_ids = None
        self.focused_face = self._focus_mask = self._saved_camera = None
        self._layer = self._samples = self._probe = None
        self.face_mode = False
        self.receiver_mode = False
        self._dragged = self._secondary = False
        self.visible = self.palette = self.cfg = None
        self.clip_axis, self.clip_fraction = 2, .5
        self.plane_visible = True
        self._nav = []
        self._hover = self._nav_press = None
        self._buffer = self._render_key = self._segment_key = None
        self._bounds = np.empty(4, np.int32)
        self._segments = []
        self.ray_count = 48
        self.editing_source = False
        self.selected = 0
        self.press = self.last = None
        self._refine = C.QTimer(self)
        self._refine.setSingleShot(True)
        self._refine.setInterval(120)
        self._refine.timeout.connect(self.update)
        self.reset()

    def reset(self):
        self._fit = None
        self.zoom, self.pan = 1., np.zeros(2)
        self.orient('iso')

    def orient(self, name):
        """Direction changes preserve magnification and the projected model centre."""
        angles = {'iso': (30., 26.), 'front': (0., 0.), 'top': (0., 90.),
                  'right': (90., 0.), 'back': (180., 0.),
                  'left': (-90., 0.), 'bottom': (0., -90.)}
        if name in angles:
            self.azimuth, self.elevation = angles[name]
        elif name == 'fit':
            self._fit = None
            self.zoom, self.pan = 1., np.zeros(2)
        else:
            raise ValueError('未知视图方向 '+str(name))
        self._refine.stop()
        self.update()

    def model(self, cfg, parts, result=None):
        self.leave_receiver()
        # A solve replaces the paths, not the user's view of the same assembly.
        keep_view = (result is not None and self.cfg is not None
                     and cfg.get('cache') == self.cfg.get('cache')
                     and len(parts) == len(self.visible))
        self.cfg, self.result = cfg, result
        self._parts = parts
        self._layer = self._samples = self._probe = None
        if not parts:
            # A draft can follow a solved assembly. Release its picking and display data.
            self.triangles = self.hit = self.tri_hit = self._marked = self._face_ids = None
            self.visible = self.palette = self.ids = self._offsets = None
            self._buffer = self._render_key = self._segment_key = None
            self.rays, self._nav, self._segments = [], [], []
            self.reset()
            return
        self.triangles = np.ascontiguousarray(np.concatenate([p['mesh'] for p in parts]), dtype=np.float32)
        self.ids = np.repeat(np.arange(len(parts), dtype=np.int32), [len(p['mesh']) for p in parts])
        self._offsets = np.cumsum([0] + [len(p['mesh']) for p in parts])
        self._face_ids = np.full(len(self.ids), -1, np.int32)
        for part, first, end in zip(parts, self._offsets, self._offsets[1:]):
            if part.get('face_ids') is not None:
                self._face_ids[first:end] = part['face_ids']
        self._marked = np.zeros(len(self.ids), dtype=np.bool_)
        self.tri_hit = None
        self.lo = np.min([p['bbox'][0] for p in parts], axis=0).astype(float)
        self.hi = np.max([p['bbox'][1] for p in parts], axis=0).astype(float)
        self.origin = (self.hi+self.lo)/2
        self.span = np.maximum(self.hi-self.lo, 1e-5)
        # These eight corners are only used for fitting the camera. Rendering
        # and picking use all triangles, including submillimetre CAD details.
        self._corners = np.array([[x, y, z] for x in (self.lo[0],self.hi[0])
                                  for y in (self.lo[1],self.hi[1])
                                  for z in (self.lo[2],self.hi[2])])
        self._buffer = self._render_key = self._segment_key = self.hit = None
        if not keep_view:
            self.visible = np.ones(len(parts), dtype=np.bool_)
            self.reset()
        self.rays = []
        if result is not None:
            paths = np.asarray(result['paths'])
            channels = np.asarray(result['path_rgb'])
            for k in range(3):
                self.rays.append(paths[channels == k])
        self.materials(cfg['materials'])

    def focus_receiver(self, part, fid):
        """Frame a single CAD face without altering visibility or the solved field."""
        mask = (self.ids == part) & (self._face_ids == fid)
        tri = self.triangles[mask].astype(float)
        if not len(tri):
            return
        if self._saved_camera is None:
            self._saved_camera = self.azimuth, self.elevation, self.zoom, self.pan.copy(), self._fit
        self.focused_face, self._focus_mask = (part, fid), mask
        self._focus_center = (tri.max(axis=(0, 1)) + tri.min(axis=(0, 1))) * .5
        normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        n = normals.sum(axis=0)
        # A closed or rolled surface can have no dominant outward normal.
        if np.linalg.norm(n) < .05 * np.linalg.norm(normals, axis=1).sum():
            n = normals[np.argmax(np.linalg.norm(normals, axis=1))]
        self.azimuth = math.degrees(math.atan2(n[0], n[2]))
        self.elevation = math.degrees(math.atan2(n[1], math.hypot(n[0], n[2])))
        axes = view_axes(self.azimuth, self.elevation)
        projected = (tri.reshape(-1, 3) - self._focus_center) @ axes[:2].T
        self._focus_size = np.maximum(2 * np.abs(projected).max(axis=0), 1.e-6)
        self.zoom, self.pan = 1., np.zeros(2)
        self._render_key = self._probe = None
        self.update()

    def leave_receiver(self):
        if self._saved_camera is None:
            return
        self.azimuth, self.elevation, self.zoom, self.pan, self._fit = self._saved_camera
        self.focused_face = self._focus_mask = self._saved_camera = None
        self._render_key = self._probe = None
        self.update()

    def materials(self, values):
        self.palette = np.array([part_color(m, j) for j, m in enumerate(values)], np.uint8)
        self.update()

    def set_receiver_layer(self, mode, log=False):
        log = mode == 'incident' and log
        if mode == 'off':
            if self._layer is None:
                return
            self._layer = None
        else:
            if self._layer and (self._layer.mode, self._layer.log) == (mode, log):
                return
            self._layer = ReceiverLayer(self.cfg, self._parts, self._offsets, self.result, mode, log)
        self._render_key = self._samples = self._probe = None
        self.update()

    def highlight_face(self, part_index, tri_indices):
        """Mark local triangle indices for display only."""
        self.highlight_faces([(part_index, tri_indices)])

    def highlight_faces(self, selections):
        """Replace all highlighted triangles, keeping each part's indices local."""
        if self._marked is None:
            return
        marked = np.zeros_like(self._marked)
        for part_index, tri_indices in selections:
            if not 0 <= part_index < len(self._offsets)-1:
                raise ValueError('选择的实体超出范围')
            first, end = self._offsets[part_index:part_index+2]
            local = np.asarray(tri_indices, dtype=np.int64).ravel()
            if np.any(local < 0) or np.any(local >= end-first):
                raise ValueError('选择的三角片超出范围')
            marked[first+local] = True
        self._marked = marked
        self._render_key = None
        self.update()

    def clear_face(self):
        if self._marked is not None and self._marked.any():
            self._marked.fill(False)
            self._render_key = None
            self.update()

    def _lamps(self):
        for n, lamp in enumerate([self.cfg, *self.cfg.get('extra_sources', [])], 1):
            if not lamp.get('enabled', True):
                continue
            try:
                src = np.asarray(lamp.get('source'), dtype=float)
            except (ValueError, TypeError):
                continue
            if src.shape == (3,) and np.isfinite(src).all():
                yield n, src

    def paintEvent(self, event):
        p = G.QPainter(self)
        try:
            self._draw(p)
        finally:
            p.end()

    def preview_motion(self):
        # Refine a paused drag even if the mouse button is still down.
        self._refine.start()
        self.update()

    def finish_motion(self):
        self._refine.stop()
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.triangles is not None and event.oldSize().isValid():
            self.preview_motion()

    def _receiver(self):
        i, j = ['XYZ'.index(a) for a in axes_of(self.cfg)]
        u, v = np.eye(3)[[i, j]] * self.cfg['width']*.5
        return np.asarray(self.cfg['detector']) + [u+v, u-v, -u-v, -u+v]

    def _viewport_center(self):
        return np.array([self.width()*.5, self.height()*.516])

    def _camera(self, axes, plane):
        if self.focused_face is not None:
            w, h = self.width(), self.height()
            scale = min(.63*w/self._focus_size[0], .75*h/self._focus_size[1]) * self.zoom
            center = (self._focus_center-self.origin) @ axes[:2].T * [scale, -scale]
            return scale, self._viewport_center() + self.pan - center
        # Delay the first fit until the widget has its layout size. Cache both
        # the scale and the offset of the model origin in screen coordinates.
        if self._fit is None:
            self._fit = self._fit_camera(axes, plane)
        scale, offset = self._fit
        return scale*self.zoom, self._viewport_center() + self.pan + offset*self.zoom

    def _fit_camera(self, axes, plane):
        # Fit against projected bounds. Receiver visibility should not change
        # magnification while comparing paths, so include its extent either way.
        corners = self._corners.copy()
        if self.clip_axis >= 0:
            # Keep the view stable during slider use. Fit the half-section
            # for a near-centre cut; retain most of the envelope as margin.
            a = self.clip_axis
            fraction = max(.54, self.clip_fraction)
            corners[:,a] = np.minimum(corners[:,a], self.lo[a]+fraction*self.span[a])
        limits = np.vstack([corners, plane, *(s for _, s in self._lamps())])
        projected = (limits-self.origin) @ axes[:2].T * [1., -1.]
        low, high = projected.min(axis=0), projected.max(axis=0)
        w, h = self.width(), self.height()
        extent = np.maximum(high-low, 1.e-6)
        margin = min(109., .145*w)
        scale = min((w-2*margin)/extent[0], h*.845/extent[1])
        offset = -scale*(low+high)*.5
        # Balance the visible mass of a half model against the very thin
        # wireframe of the receiver. Preserve true scale and axis alignment.
        if self.clip_axis >= 0:
            work = (corners-self.origin) @ axes[:2].T * [1., -1.]
            shift = ((low+high) - (work.min(axis=0)+work.max(axis=0)))*.26
            offset += np.clip(shift * scale, [-w*.035, -h*.025], [w*.035, h*.025])
        return scale, offset

    @staticmethod
    def _font(height, bold=False):
        font = G.QFont(TEXT_FONT)
        font.setPixelSize(height)
        font.setWeight(G.QFont.DemiBold if bold else G.QFont.Normal)
        return font

    def _plane(self, p, projected):
        p.save()
        pen = G.QPen(G.QColor(34, 122, 173, 195), 1.05)
        pen.setDashPattern([5., 4.])
        p.setPen(pen)
        p.setBrush(Qt.NoBrush if self._layer else G.QColor(43, 150, 208, 12))
        p.drawPolygon(G.QPolygonF([C.QPointF(*q) for q in projected]))
        p.setPen(G.QPen(G.QColor(23, 123, 182, 240), 1.7))
        for i, a in enumerate(projected):
            for j in (1, -1):
                d = projected[(i+j)%4]-a
                b = a+d*min(.25, 12./max(np.linalg.norm(d), 1.))
                p.drawLine(C.QLineF(*a, *b))
        p.restore()

    def _ray_lines(self, plane, co, cut):
        positions = [s for _, s in self._lamps()]
        key = (self.ray_count, co, cut, plane.tobytes(), tuple(map(tuple, positions)))
        if key == self._segment_key:
            return self._segments
        self._segment_key = key
        self._segments = []
        if not self.ray_count or not self.rays:
            return []
        totals = np.array([len(q) for q in self.rays])
        target = min(self.ray_count, totals.sum())
        if not target:
            return []
        # Preserve RGB proportions even when only a subset is displayed.
        counts = np.rint(target*totals/totals.sum()).astype(int)
        while counts.sum() < target:
            counts[np.argmax(totals-counts)] += 1
        while counts.sum() > target:
            counts[np.argmax(counts)] -= 1
        bounds = np.vstack([self.lo, self.hi, plane, *positions])
        low = np.min(bounds, axis=0) - .25
        high = np.max(bounds, axis=0) + .25
        # Apply the same cut plane to paths so paths in removed material
        # are not confused with rays inside the air gap.
        if co >= 0:
            high[co] = min(cut, high[co])
        for k, rays in enumerate(self.rays):
            if counts[k]:
                segments = bounded_lines(rays[:counts[k]], low, high)
                if len(segments):
                    self._segments.append((k, segments))
        return self._segments

    def _paths(self, p, plane, co, cut, project):
        p.save()
        colors = ['#ec3648', '#00b469', '#2268f2']
        for channel, segments in self._ray_lines(plane, co, cut):
            # Project the endpoints together and pass contiguous double-precision
            # QLineFs to Qt instead of allocating a Python object for each bounce.
            paths = sip.array(C.QLineF, len(segments))
            np.frombuffer(paths, np.float64).reshape(-1, 2)[:] = project(segments.reshape(-1, 3))
            alpha = int(np.clip(960/math.sqrt(max(1, self.ray_count)), 41, 212))
            # Keep the rays legible over the shaded parts and the white canvas.
            if self.ray_count <= 96:
                p.setPen(G.QPen(G.QColor(255, 255, 255, alpha//2), 2.15))
                p.drawLines(paths)
            color = G.QColor(colors[channel])
            color.setAlpha(alpha)
            p.setPen(G.QPen(color, 1.2))
            p.drawLines(paths)
        p.restore()

    def _lamp_markers(self, p, co, cut, project):
        # Lamp positions follow current inputs, independently of sampled paths.
        p.save()
        lamps = list(self._lamps())
        for n, src in lamps:
            if co >= 0 and src[co] > cut+1.e-6:
                continue
            q = C.QPointF(*project(src))
            if self.editing_source and n == 1:
                axis, _, _ = source_basis(self.cfg['axis'], self.cfg.get('tilt', 0.),
                                          self.cfg.get('azimuth', 0.))
                delta = project(src + axis) - project(src)
                length = np.linalg.norm(delta)
                if length > 1.e-6:
                    unit = C.QPointF(*(delta / length))
                    side = C.QPointF(-unit.y(), unit.x())
                    end = q + unit * 25.
                    for color, width in (('#ffffff', 4.), ('#ad5b07', 2.)):
                        p.setPen(G.QPen(G.QColor(color), width))
                        p.drawLine(q, end)
                        p.drawLine(end, end - unit*6. + side*4.)
                        p.drawLine(end, end - unit*6. - side*4.)
            glow = G.QRadialGradient(q, 13.)
            glow.setColorAt(0., G.QColor(255, 241, 175, 193))
            glow.setColorAt(1., G.QColor(255, 187, 86, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(G.QBrush(glow))
            p.drawEllipse(q, 13., 13.)
            p.setPen(G.QPen(G.QColor('#ad5b07'), 1.2))
            p.setBrush(G.QColor('#ffb44a'))
            p.drawEllipse(q, 3.1, 3.1)
            if self.cfg.get('extra_sources') and len(lamps) <= 24:
                p.setFont(self._font(10, True))
                p.setPen(Qt.NoPen)
                p.setBrush(G.QColor(13, 34, 56, 197))
                rect = C.QRectF(q.x()+4, q.y()-17, 20., 14.)
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(G.QColor('#ffe9b5'))
                p.drawText(rect, Qt.AlignCenter, str(n))
        p.restore()

    def _render_mesh(self, preview=False):
        """Share the full-resolution raster between drawing and precise picking."""
        w, h = self.width(), self.height()
        axes = view_axes(self.azimuth, self.elevation)
        plane = self._receiver()
        scale, middle = self._camera(axes, plane)
        co = self.clip_axis if self.focused_face is None else -1
        cut = float(self.lo[co] + self.span[co]*self.clip_fraction)
        # Supersample small views even during motion. For larger views aim
        # for the display density, with at least one sample per logical pixel.
        budget = 2_250_000 if preview else 4_500_000
        target = self.devicePixelRatioF() if preview and 4*w*h > budget else 2.
        ss = max(1., min(target, math.sqrt(budget / (w*h))))
        key = (w, h, ss, self.azimuth, self.elevation, scale, tuple(middle), self.selected,
               co, cut, self.palette.tobytes(), self.visible.tobytes())
        if key != self._render_key:
            height, width = math.ceil(h*ss), math.ceil(w*ss)
            layer = self._layer
            barycentric = (np.empty((height, width, 2), np.float32)
                           if layer and len(layer.cells) else _NO_BARYCENTRIC)
            self._buffer, self.hit, self.tri_hit, depth = _raster(
                self.triangles, self.ids, axes, self.origin, self.palette,
                self.visible, int(self.selected), co, cut, float(scale*ss),
                height, width, float(middle[0]*ss), float(middle[1]*ss),
                self._marked, barycentric, self._face_ids, ss, self._bounds, self._focus_mask)
            if layer:
                uv = layer.project(axes, self.origin, scale*ss, middle*ss)
                self._samples, self._shown = _paint_receivers(
                    self._buffer, self.tri_hit, depth, self._marked, layer.tags, layer.colors, uv, layer.n,
                    barycentric, layer.cells, layer.cuts, self._bounds)
            self._render_key = key
        self.ss = ss
        return axes, plane, scale, middle, co, cut

    def _draw(self, p):
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), G.QColor(VIEW_BG))
        if self.triangles is None:
            p.setPen(G.QColor('#51667e'))
            p.drawText(self.rect(), Qt.AlignCenter, '将 STEP、STP 或 NPZ 模型拖到此处')
            return
        axes, plane, scale, middle, co, cut = self._render_mesh(self._refine.isActive())
        p.setRenderHint(G.QPainter.SmoothPixmapTransform)
        p.setRenderHint(G.QPainter.Antialiasing)
        def project(v):
            return (v-self.origin) @ axes[:2].T * np.array([scale, -scale]) + middle

        x, y, right, bottom = self._bounds / self.ss
        if right > x and bottom > y:
            rows, cols = self.hit.shape
            image = G.QImage(self._buffer.data, cols, rows, cols*4, G.QImage.Format_RGBA8888_Premultiplied)
            p.save()
            # Leave a border for bilinear filtering and keep the full image
            # transform so the model stays registered with probes and rays.
            rect = C.QRectF(x-2, y-2, right-x+4, bottom-y+4).toAlignedRect()
            p.setClipRect(rect, Qt.IntersectClip)
            p.drawImage(C.QRectF(self.rect()), image, C.QRectF(0., 0., w*self.ss, h*self.ss))
            p.restore()
        if self.plane_visible and self.focused_face is None:
            self._plane(p, project(plane))
        if self.focused_face is None:
            if self.ray_count:
                self._paths(p, plane, co, cut, project)
            if not self._layer or self.ray_count or self.editing_source:
                self._lamp_markers(p, co, cut, project)
        self._nav_draw(p, axes)
        self._axis_and_scale(p, axes, scale)
        if self._layer:
            self._receiver_legend(p)

    def _pixel_at(self, pos):
        if not (0 <= pos.x() < self.width() and 0 <= pos.y() < self.height()):
            return -1, -1
        return math.floor(pos.y()*self.ss), math.floor(pos.x()*self.ss)

    def _sample_at(self, pos):
        if pos is not None and self._samples is not None:
            y, x = self._pixel_at(pos)
            if 0 <= y < self._samples.shape[0] and 0 <= x < self._samples.shape[1]:
                return int(self._samples[y, x])
        return -1

    def _receiver_legend(self, p):
        layer = self._layer
        k = self._sample_at(self._probe)
        if not self._shown:
            subject = '当前视图无覆盖'
        elif self.focused_face is not None:
            subject = '零件 %d  ·  面 %d' % self.focused_face
        elif len(layer.faces) == 1 or k >= 0:
            face = layer.faces[max(k, 0) // max(1, layer.n * layer.n)]
            subject = f"零件 {face['part']}  ·  面 {face['id']}"
        else:
            subject = f'{len(layer.faces)} 个接收面'
        if k < 0 and self._shown and not layer.n and len(layer.faces) == 1:
            k = 0
        value = f'{layer.values[k]:,.5g} {layer.unit}' if k >= 0 else '悬停读数' if self._shown else ''
        p.save()
        p.translate(14., 42.)
        bar = max(44, min(156, self.height()-226))
        p.setPen(G.QPen(G.QColor(152, 192, 216, 95), 1.))
        p.setBrush(G.QColor(10, 28, 47, 231))
        p.drawRoundedRect(C.QRectF(0., 0., 120., bar+88.), 7., 7.)
        p.setPen(G.QColor('#ebf5ff'))
        p.setFont(self._font(11 if layer.log else 12, True))
        p.drawText(11, 19, layer.title)
        p.drawText(C.QRectF(11, 5, 98, 18), Qt.AlignRight | Qt.AlignVCenter, layer.unit)
        p.setFont(self._font(11))
        p.setPen(G.QColor('#c1d9f6'))
        p.drawText(11, 36, p.fontMetrics().elidedText(subject, Qt.ElideRight, 100))
        gradient = G.QLinearGradient(0., 51.+bar, 0., 51.)
        for j, color in enumerate(HEAT_COLORS):
            gradient.setColorAt(j/(len(HEAT_COLORS)-1), G.QColor(color if layer.ticks is not None else HEAT_COLORS[0]))
        p.setPen(G.QPen(G.QColor(222, 239, 255, 110), .8))
        p.setBrush(G.QBrush(gradient))
        p.drawRoundedRect(C.QRectF(12., 51., 13., bar), 2., 2.)
        p.setPen(G.QColor('#d6e6f7'))
        if layer.ticks is None:
            p.drawText(37, 55+bar//2, '全部为 0')
        else:
            for j in range(0, 5, 1 if bar >= 88 else 2):
                y = 51 + round(bar*(1.-j/4))
                p.drawLine(25, y, 30, y)
                p.drawText(37, y+4, scaled(layer.ticks[j]))
        p.setPen(G.QColor('#88e5ff' if k >= 0 else '#a2bbd5'))
        p.setFont(self._font(12 if k >= 0 else 11, k >= 0))
        p.drawText(11, 75+bar, value)
        p.restore()

    def _axis_and_scale(self, p, axes, scale):
        p.save()
        w, h = self.width(), self.height()
        center = np.array([53., h-52.])
        p.setFont(self._font(11, True))
        for i in np.argsort(axes[2]):
            vec = axes[:2, i]*[29., -29.]
            if np.linalg.norm(vec) < 3.:
                continue
            ink = G.QColor(['#cb3542', '#098453', '#1468cf'][i])
            p.setPen(G.QPen(ink, 1.7))
            p.drawLine(C.QLineF(*center, *(center+vec)))
            p.setBrush(ink)
            p.drawEllipse(C.QPointF(*(center+vec)), 1.7, 1.7)
            pos = center + vec + vec/max(1., np.linalg.norm(vec))*10.5
            p.drawText(C.QRectF(pos[0]-8, pos[1]-8, 16., 16.), Qt.AlignCenter, 'XYZ'[i])
        p.setPen(G.QPen(G.QColor('#30445c'), 1.1))
        p.setBrush(G.QColor('#d7e4f4'))
        p.drawEllipse(C.QPointF(*center), 3.1, 3.1)
        target = min(116, w*.155)/scale
        decade = 10**math.floor(math.log10(target))
        tick = max(q for q in [1., 2., 2.5, 5.] if q <= target/decade+1e-12)*decade
        left, right, y = w-22.-tick*scale, w-22., h-24.
        p.setPen(G.QPen(G.QColor('#415973'), 1.2))
        p.drawLine(C.QLineF(left, y, right, y))
        for i in range(5):
            x = left + (right-left)*i/4.
            p.drawLine(C.QLineF(x, y, x, y-(6. if i in (0, 4) else 3.)))
        p.setFont(self._font(11))
        p.drawText(C.QRectF((left+right)/2.-35., y-25., 70., 16.), Qt.AlignCenter, f'{tick:g} mm')
        p.restore()

    def _nav_draw(self, p, axes):
        """The cube follows the model. Its visible faces snap to orthographic views."""
        p.save()
        self._nav = []
        cx, cy = self.width()-62., 57.
        center = np.array([cx, cy])
        face_labels = {
            (0, 1): ('right','右'), (0,-1): ('left','左'),
            (1, 1): ('top','上'), (1,-1): ('bottom','下'),
            (2, 1): ('front','前'), (2,-1): ('back','后')}
        for i in np.argsort(np.abs(axes[2])):
            if abs(axes[2, i]) < .02:
                continue
            sign = 1 if axes[2,i] > 0 else -1
            key, title = face_labels[i,sign]
            a, b = (i+1)%3, (i+2)%3
            m = np.zeros((4,3))
            m[:,i], m[:,a], m[:,b] = sign, [-1,1,1,-1], [-1,-1,1,1]
            points = m @ axes[:2].T*[22., -22.] + center
            face = G.QPolygonF([C.QPointF(*q) for q in points])
            self._nav.append((key, face))
            active = self._hover == key
            p.setBrush(G.QColor('#8ddaff' if active else ('#b2c6db','#eef4fc','#d4e2f1')[i]))
            p.setPen(G.QPen(G.QColor('#526a84'), 1.1))
            p.drawPolygon(face)
            if abs(axes[2,i]) > .27:
                x, y = points.mean(axis=0)
                p.setFont(self._font(10 if abs(axes[2,i]) < .45 else 12, True))
                p.setPen(G.QColor('#123452'))
                p.drawText(C.QRectF(x-11., y-9., 22., 18.), Qt.AlignCenter, title)
        # Home works even when only a single face of the cube is visible.
        home = C.QRectF(cx-57, cy-48, 21, 21)
        self._nav.append(('home', G.QPolygonF(home)))
        p.translate(home.center())
        p.setBrush(Qt.NoBrush)
        p.setPen(G.QPen(G.QColor('#1262c5' if self._hover == 'home' else '#51667e'), 1.4))
        p.drawPolyline(G.QPolygonF([C.QPointF(x,y) for x,y in
            [(-7,0),(0,-6),(7,0),(5,0),(5,6),(1.7,6),(1.7,2),(-1.7,2),(-1.7,6),(-5,6),(-5,0)]]))
        p.restore()

    def _nav_at(self, p):
        for key, poly in self._nav:
            if poly.containsPoint(C.QPointF(p), Qt.OddEvenFill):
                return key
        return None

    def _idle_cursor(self):
        return Qt.CrossCursor if self.receiver_mode else Qt.OpenHandCursor

    def event(self, event):
        # Keep generic navigation hints from covering the sampled grid cell.
        if event.type() == C.QEvent.ToolTip and self._sample_at(event.pos()) >= 0:
            W.QToolTip.hideText()
            return True
        return super().event(event)

    def set_receiver_mode(self, enabled):
        self.receiver_mode = enabled
        self.setCursor(self._idle_cursor())

    def mousePressEvent(self, event):
        # Qt maps the physical Control key to Meta on macOS. Keep the gesture
        # consistent even when the key is released before the mouse button.
        self._secondary = event.button() == Qt.RightButton or (
            MACOS and event.button() == Qt.LeftButton and bool(event.modifiers() & Qt.MetaModifier))
        self._nav_press = self._nav_at(event.pos())
        if self._nav_press:
            return
        self.press = self.last = event.pos()
        self._dragged = False
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.last is None:
            key = self._nav_at(event.pos())
            if self._layer:
                before = self._sample_at(self._probe)
                self._probe = None if key else event.pos()
                if before != self._sample_at(self._probe):
                    self.update(12, 40, 124, 248)
            if self._hover != key:
                self._hover = key
                self.setCursor(Qt.PointingHandCursor if key else self._idle_cursor())
                self.update(self.width()-124, 0, 124, 116)
            return
        if not self._dragged and (event.pos()-self.press).manhattanLength() < 4:
            return
        self._dragged = True
        self._probe = None
        d = event.pos()-self.last
        self.last = event.pos()
        if not self._secondary and event.buttons() & Qt.LeftButton and not event.modifiers() & Qt.ShiftModifier:
            self.azimuth -= d.x()*.42
            self.elevation = float(np.clip(self.elevation+d.y()*.42, -90., 90.))
        else:
            self.pan += [d.x(), d.y()]
        self.preview_motion()

    def leaveEvent(self, event):
        if self._hover or self._probe is not None:
            self.update()
        self._hover = self._probe = None
        self.setCursor(self._idle_cursor())

    def _pick_at(self, pos):
        """Return part and local triangle, using -1 for background or cut fill."""
        # A click can arrive before the wheel timer or even the next paint.
        self._refine.stop()
        self._render_mesh()
        j, i = self._pixel_at(pos)
        if not (0 <= j < self.hit.shape[0] and 0 <= i < self.hit.shape[1]):
            return -1, -1
        part = int(self.hit[j, i])
        tri = int(self.tri_hit[j, i])
        return part, int(tri - self._offsets[part]) if part >= 0 and tri >= 0 else -1

    def mouseReleaseEvent(self, event):
        if self._nav_press:
            if (event.button() == Qt.LeftButton and not self._secondary
                    and self._nav_press == self._nav_at(event.pos())):
                if self._nav_press == 'home':
                    self.reset()
                else:
                    self.orient(self._nav_press)
            self._nav_press = self._hover = None
            self.setCursor(self._idle_cursor())
            return
        click = (self.press is not None and not self._dragged
                 and (event.pos()-self.press).manhattanLength() < 4)
        # Release before a modal menu or dialog starts its own event loop.
        self.press = self.last = None
        self.setCursor(self._idle_cursor())
        self.finish_motion()
        if not click or self.triangles is None:
            return
        if self._secondary:
            if not self.face_mode:
                self.contextRequested.emit(*self._pick_at(event.pos()), event.globalPos())
            return
        if event.button() != Qt.LeftButton:
            return
        part, local = self._pick_at(event.pos())
        if part < 0:
            return
        if not (self.receiver_mode or self.face_mode or event.modifiers() & Qt.ShiftModifier):
            self.clear_face()
            self.picked.emit(part)
        elif local < 0:
            W.QToolTip.showText(event.globalPos(), '剖切填充仅用于显示，请点击实体表面。', self)
        elif self.receiver_mode and not self.face_mode:
            self.receiverPicked.emit(part, local)
        else:
            self.highlight_face(part, [local])
            self.facePicked.emit(part, local)

    def wheelEvent(self, event):
        prev = self.zoom
        delta = event.angleDelta().y() or event.pixelDelta().y()
        self.zoom = float(np.clip(prev * 1.15**(delta/120), .075, 60))
        offset = np.array([event.x(), event.y()]) - self._viewport_center()
        self.pan = (self.pan - offset)*(self.zoom/prev) + offset
        self.preview_motion()
        event.accept()
