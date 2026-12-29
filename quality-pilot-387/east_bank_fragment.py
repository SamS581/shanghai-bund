"""Exclude one disconnected, unsupported depth fragment in the Dec 24 pilot."""
import bpy
import bmesh

scene = bpy.context.scene
assert 'CP1314 packed pilot east quay' in scene.objects
obj = scene.objects['fixed source-material far skyline depth mesh']
bm = bmesh.new()
bm.from_mesh(obj.data)
assert len(bm.verts) == 29497
matches = []
for v in bm.verts:
    if v.tag:
        continue
    v.tag = True
    component = [v]
    for p in component:
        for edge in p.link_edges:
            w = edge.other_vert(p)
            if not w.tag:
                w.tag = True
                component.append(w)
    if len(component) != 202:
        continue
    xyz = [obj.matrix_world @ p.co for p in component]
    bounds = [(round(min(axis)), round(max(axis))) for axis in zip(*xyz)]
    if bounds == [(730,916), (326,437), (33,110)]:
        matches.append(component)
assert len(matches) == 1
before = len(bm.faces)
bmesh.ops.delete(bm, geom=matches[0], context='VERTS')
print('Excluded detached faces', before-len(bm.faces))
obj.data = obj.data.copy()
bm.to_mesh(obj.data)
bm.free()
obj.data.update()
