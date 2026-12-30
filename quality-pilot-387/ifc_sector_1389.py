"""Private CP959 diagnostic. Coarse far-sector cull only, never render ground from it.
Run with Blender -b --disable-autoexec scene.blend -P this.py -- /absolute/new.blend
"""
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

scene = bpy.context.scene
out = Path(sys.argv[sys.argv.index('--')+1])
if out.exists() or not out.is_absolute():
    raise ValueError('Choose an unused absolute output path')
legacy = scene.objects['measured eastFacadeLandmarks']
assert len(legacy.data.polygons) == 3612
for uid in ('164968674', '423304682'):
    tower = scene.objects['solid east context '+uid]
    assert not tower.hide_render
    print(tower.name, tower.dimensions[:])

sector = bpy.data.scenes.new('Far field')
sector.world = scene.world
sector.camera = scene.camera
sector.collection.objects.link(scene.camera)
deps = bpy.context.evaluated_depsgraph_get()
meshes = []
for obj in scene.objects:
    if obj.hide_render:
        continue
    if obj.type == 'LIGHT' and obj.data.type == 'SUN':
        sector.collection.objects.link(obj)
    if obj.type != 'MESH':
        continue
    box = np.array([tuple(obj.matrix_world @ Vector(p)) for p in obj.bound_box])
    x, y, z = box.max(axis=0)
    if x < 90 or box[:,1].min() > 550 or y < -500 or z < 100:
        continue
    sector.collection.objects.link(obj)
    meshes.append((obj.name, BVHTree.FromObject(obj, deps), obj.matrix_world.inverted()))
print('Sector meshes', len(meshes))
# Synthetic diagnostic framing only. Do not equate to reserved source probes.
rotation = Vector((1, .136, .183)).to_track_quat('-Z', 'Y')
origin = scene.camera.matrix_world.translation
for x in [220,265,305,345,370,401,435,473,505,562]:
    for y in [100,175,310]:
        direction = rotation @ Vector(((x-340)*36/680/136,(240-y)*36/680/136,-1))
        hits = []
        for name, tree, inverse in meshes:
            point = tree.ray_cast(inverse @ origin, inverse.to_3x3() @ direction)[0]
            if point is not None:
                hits.append(((inverse.inverted() @ point-origin).length, name))
        print(x, y, sorted(hits)[:3])
sector.render.engine = 'CYCLES'
for key in ('view_transform','look','exposure'):
    setattr(sector.view_settings, key, getattr(scene.view_settings, key))
bpy.data.libraries.write(str(out), {sector})
