"""Scoped CP959 vertical correction. Preserve original plaza base and plan.
https://www.eocengineers.com/projects/apple-pudong-109/
Map © OpenStreetMap contributors ODbL https://www.openstreetmap.org/copyright
"""
import json
from pathlib import Path
import bpy
import numpy as np


def correct():
    uid = '255624910'
    obj = bpy.context.scene.objects['solid east context '+uid]
    data = json.loads(Path('data/bund-osm.json').read_text())
    building = next(item for item in data['east'] if item['id']==uid)
    assert building['name']=='Apple Pudong' and not obj.hide_render
    ring = np.array(building['ring'])*[1,-1] - [.45,0]
    def vertices():
        return np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])
    pts = vertices()
    distances = np.linalg.norm(ring[:,None,:]-pts[None,:,:2],axis=2)
    assert len(ring)==27 and max(distances.min(0).max(),distances.min(1).max()) < .001
    low, high = pts[:,2].min(), pts[:,2].max()
    assert abs(low+3.4)<.001 and abs(high-low-232.1)<.001
    obj.data = obj.data.copy()
    inverse = obj.matrix_world.inverted()
    for v in obj.data.vertices:
        world = obj.matrix_world @ v.co
        world.z = low + (world.z-low)*13/(high-low)
        v.co = inverse @ world
    obj.data.update()
    result = vertices()
    assert np.abs(result[:,:2]-pts[:,:2]).max()<.001
    assert abs(result[:,2].min()-low)<.001 and abs(np.ptp(result[:,2])-13)<.001
    print('Verified mapped entry', len(ring), 'corners, height', np.ptp(result[:,2]), flush=True)


if __name__ == '__main__':
    correct()
