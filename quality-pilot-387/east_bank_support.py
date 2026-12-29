"""Run from repo root with Blender -b scene.blend -P quality-pilot-387/east_bank_support.py.
Map data © OpenStreetMap contributors, ODbL (openstreetmap.org/copyright).
"""
import json
from pathlib import Path
from statistics import median

import bpy
import numpy as np


def survey():
    data = json.loads(Path('data/bund-osm.json').read_text())
    rows = np.array(data['shoreline'], dtype=float)
    assert np.all(np.diff(rows[:, 0]) > 0) and np.all(rows[:, 2] > rows[:, 1])
    bases, residuals, setbacks = [], [], []
    pairs = []
    visible = 0
    for building in data['east']:
        obj = bpy.context.scene.objects.get('solid east context ' + building['id'])
        if not obj or obj.type != 'MESH':
            continue
        ring = np.asarray(building['ring']) * [1, -1]
        verts = np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])
        base = verts[:, 2].min()
        foot = verts[verts[:, 2] < base + .01, :2]
        visible += int(not obj.hide_render)
        pairs.append((ring, foot, float(base)))
    if len(pairs) < 10:
        raise ValueError('Insufficient map overlap')
    # Extrema survive repeated wall vertices. Verify every corner after translation.
    shift = np.median([f.min(0)-r.min(0) for r,f,_ in pairs], axis=0)
    print('Native XY minus reflected map XY', shift)
    rows[:, 0] -= shift[1]
    rows[:, 1:] += shift[0]
    for ring, foot, base in pairs:
        ring = ring + shift
        errors = np.linalg.norm(ring[:, None] - foot[None], axis=2).min(axis=1)
        residuals.append(float(errors.max()))
        if errors.max() >= .10:
            continue
        bases.append(float(base))
        # Include bank breakpoints inside each edge, not just building corners.
        for a, b in zip(ring, np.roll(ring, 1, axis=0)):
            y0, y1 = -a[1], -b[1]
            points = [y0, y1]
            if y0 != y1:
                points.extend(rows[(rows[:, 0] > min(y0, y1)) &
                                   (rows[:, 0] < max(y0, y1)), 0])
            for y in points:
                if rows[0, 0] <= y <= rows[-1, 0]:
                    x = a[0] if y0 == y1 else a[0] + (b[0]-a[0])*(y-y0)/(y1-y0)
                    setbacks.append(float(x - np.interp(y, rows[:, 0], rows[:, 2])))
            if y0 == y1 and rows[0, 0] <= y0 <= rows[-1, 0]:
                setbacks.append(float(b[0] - np.interp(y0, rows[:, 0], rows[:, 2])))
    if not bases or not setbacks:
        raise ValueError('No aligned in-range east context')
    print(dict(render_enabled=visible, matches=len(bases), compared=len(residuals), base_min=min(bases),
               base_median=median(bases), base_max=max(bases),
               min_east_setback=min(setbacks), max_error=max(residuals)))
    return rows, bases, setbacks


if __name__ == '__main__':
    survey()
