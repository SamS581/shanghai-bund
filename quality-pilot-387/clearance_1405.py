"""Static body clearance diagnostic on a fresh CP1401 sector."""
from pathlib import Path
import runpy
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def check(scene,eyes):
    # Vertical capsule from 5 cm to 1.85 m above ground, radius 0.30 m.
    # Pad the test radius by half the sample spacing in both directions.
    segments=[a-b for a,b in zip(eyes,eyes[1:])]
    horizontal=max(d.xy.length for d in segments)/10
    vertical=.025+max(abs(d.z) for d in segments)/10
    radius=.30+(horizontal**2+vertical**2)**.5
    locations=[a.lerp(b,k/5) for a,b in zip(eyes,eyes[1:]) for k in range(5)]+eyes[-1:]
    probes=[eye+Vector((0,0,-1.30+.05*i)) for eye in locations for i in range(25)]
    bounds=[(min(v[i] for v in probes)-radius,max(v[i] for v in probes)+radius) for i in range(3)]
    graph=bpy.context.evaluated_depsgraph_get()
    checked=[]
    conflicts=[]
    for obj in scene.objects:
        if obj.hide_render or obj.type not in ('MESH','CURVE'):
            continue
        ev=obj.evaluated_get(graph)
        corners=[ev.matrix_world@Vector(v) for v in ev.bound_box]
        if any(max(p[i] for p in corners)<lo or min(p[i] for p in corners)>hi
               for i,(lo,hi) in enumerate(bounds)):
            continue
        mesh=ev.to_mesh()
        try:
            if not mesh.polygons:
                continue
            tree=BVHTree.FromPolygons([ev.matrix_world@v.co for v in mesh.vertices],
                                      [f.vertices[:] for f in mesh.polygons])
            checked.append(obj.name)
            for p in probes:
                hit=tree.find_nearest(p,radius)
                if hit[0] is not None:
                    conflicts.append((obj.name,tuple(p),hit[-1]))
                    break
        finally:
            ev.to_mesh_clear()
    print('Probes',len(probes),'radius',radius,'checked',checked,'conflicts',conflicts,flush=True)
    assert checked
    return {entry[0] for entry in conflicts}


if __name__=='__main__':
    rail=runpy.run_path(str(Path(__file__).with_name('rail_detail_1403.py')))
    s=bpy.context.scene
    rail['apply'](s)
    bpy.context.view_layer.update()
    eyes=rail["stage"]("walk_eye_1401")["stations"](s)
    assert not check(s,eyes)
    # Positive control between path samples, removed before returning.
    bpy.ops.mesh.primitive_cube_add(size=.04,location=eyes[24].lerp(eyes[25],.5)-Vector((0,0,.65)))
    blocker=bpy.context.object
    try:
        assert check(s,eyes)=={blocker.name}
    finally:
        bpy.data.objects.remove(blocker,do_unlink=True)
