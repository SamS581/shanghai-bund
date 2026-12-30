"""Experimental CP959 tower wing finish. Apply after the IFC overrides.
Only the upper visible facade is evidenced. Bottom and rear are not verified.
"""
from pathlib import Path
import runpy
import bpy
import bmesh

# Seam positions within the private 4236 observation. The final row precedes
# a foreground sign. Do not copy the sign onto the tower.
SEAMS = [(299,52,316),(322,25,343),(419,99,437),
         (427,105,441),(447,102,461),(522,86,542)]


def apply(source):
    scene = bpy.context.scene
    image = bpy.data.images.load(source, check_existing=True)
    assert tuple(image.size) == (5712,4284)
    legacy = scene.objects['measured eastFacadeLandmarks']
    obj = scene.objects['solid east context 281583582']
    assert len(legacy.data.polygons) == 1886 and len(obj.data.vertices) == 45
    assert len(obj.data.polygons) == 10 and abs(obj.dimensions.z-159.1)<.01
    bm = bmesh.new()
    bm.from_mesh(legacy.data)
    removed = []
    for face in bm.faces:
        x,y,z = legacy.matrix_world @ face.calc_center_median()
        if 886 < x < 913 and -193 < y < -155 and 83 < z < 172:
            removed.append(face)
    assert len(removed) == 468
    bmesh.ops.delete(bm,geom=removed,context='FACES')
    legacy.data = legacy.data.copy()
    bm.to_mesh(legacy.data)
    bm.free()
    legacy.data.update()
    make = runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish']
    material = make(image)
    material.name = 'East wing vertical glass study'
    obj.data = mesh = obj.data.copy()
    mesh.materials.append(material)
    uv = mesh.uv_layers.new(name='IFC Surface')
    for j in range(len(SEAMS)-1):
        face = mesh.polygons[j]
        assert len(face.loop_indices) == 4
        face.material_index = len(mesh.materials)-1
        for loop,k,bottom in zip(face.loop_indices,(j,j+1,j+1,j),(1,1,0,0)):
            x,y,foot = SEAMS[k]
            uv.data[loop].uv = ((3070+(foot if bottom else x))/5712,
                                1-(2160+(383 if bottom else y))/4284)
    mesh.update()
