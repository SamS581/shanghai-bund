"""Local roof silhouette hypothesis for CP959 after the 1392 material pass."""
import bpy
import bmesh
from mathutils import Vector

# Native Z, not survey elevations. Corner 1 follows the top of the old panel.
# The fall toward the join and shallower return reflect the image aspect.
HEIGHTS = (164,171,153.5,153.5,154.5,159,154,151,154)


def apply():
    obj = bpy.context.scene.objects['solid east context 281583582']
    mesh = obj.data
    assert len(mesh.polygons)==10 and mesh.uv_layers.get('IFC Surface')
    assert abs(obj.dimensions.z-159.1)<.01
    corners = [mesh.vertices[p.vertices[0]].co.xy.copy() for p in list(mesh.polygons)[:9]]
    before = [v.co.copy() for v in mesh.vertices]
    for v in mesh.vertices:
        if v.co.z < 0:
            continue
        k = min(range(9), key=lambda i:(corners[i]-v.co.xy).length)
        assert (corners[k]-v.co.xy).length < .001
        v.co.z = HEIGHTS[k]
    assert all((a.xy-b.co.xy).length==0 and (a.z>0 or a.z==b.co.z)
               for a,b in zip(before,mesh.vertices))
    # Triangulate only the nonplanar lid. Keep original facade loops and UVs.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    lids = [p for p in bm.faces if len(p.verts)==9]
    assert len(lids)==1
    bmesh.ops.triangulate(bm,faces=lids,ngon_method='EAR_CLIP')
    assert len(bm.faces)==16 and all(f.calc_area()>.001 for f in bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return [obj.matrix_world @ Vector((p.x,p.y,z)) for p,z in zip(corners,HEIGHTS)]
