"""Optional Dec 24 geometry trial. Run after east_bank_view.py, before rendering."""
from pathlib import Path
import runpy
import bpy
import bmesh

scene = bpy.context.scene
name = 'CP1314 packed pilot east quay'
assert name not in scene.objects and 'actual far east retaining shoreline' not in scene.objects
rows, bases, gaps = runpy.run_path(str(Path(__file__).with_name('east_bank_support.py')))['survey']()
assert len(bases) == 129 and min(gaps) > 7 and max(bases)-min(bases) < .001
river = scene.objects['river']
water = [(river.matrix_world @ v.co).z for v in river.data.vertices]
assert max(water)-min(water) < .001 and abs(min(water)+5.55) < .01
top, bottom = min(bases), min(water)-.4
verts, faces, indices = [], [], []
# A continuous section with a wet toe, stone facing, projecting cap and inland fill.
for j, (north, _, east) in enumerate(rows):
    section = [(east,bottom), (east,min(water)+.38), (east,top-.24),
               (east-.10,top-.24), (east-.10,top), (east+.65,top),
               (2100,top), (2100,bottom)]
    start = len(verts)
    verts.extend((x,-north,z) for x,z in section)
    if j:
        for k, mat in enumerate([0,1,2,2,2,3,3,3]):
            a, b = start+k, start+(k+1)%8
            faces.append((a-8,b-8,b,a))
            indices.append(mat)
faces.extend([tuple(range(8)), tuple(range(start,start+8))])
mesh = bpy.data.meshes.new(name)
mesh.from_pydata(verts, [], faces)
for title, color in [('wet masonry',(.055,.052,.044)), ('quay',(.21,.19,.16)),
                     ('coping',(.39,.37,.33)), ('land',(.13,.14,.10))]:
    mat = bpy.data.materials.new(name+' '+title)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color,1)
    shader.inputs['Roughness'].default_value = .38 if title == 'wet masonry' else .84
    mesh.materials.append(mat)
for poly, index in zip(mesh.polygons, indices+[3,3]):
    poly.material_index = index
bm = bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True)>0
bm.to_mesh(mesh)
bm.free()
mesh.update()
obj = bpy.data.objects.new(name, mesh)
scene.collection.objects.link(obj)
print('Bank trial',len(mesh.vertices),len(mesh.polygons))
