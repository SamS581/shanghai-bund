"""Close the visible east walk strip down to the physical river surface."""
import bpy
from mathutils import Vector


def apply(frame):
    s=bpy.context.scene
    strip=s.objects['actual far east bank walk strip']
    water=s.objects['extended physical Huangpu water']
    level=(water.matrix_world@water.data.vertices[0].co).z
    pts=[strip.matrix_world@v.co for v in strip.data.vertices]
    assert len(pts)==2584
    path=[v for v in pts[::2] if -790<=v.y<=320]
    assert all(abs(p.z-level-2.19)<.01 for p in path)
    assert all(abs(a.y-b.y-3)<.001 for a,b in zip(path,path[1:]))
    # Water stain, retaining face, projecting lip and capped parapet.
    profile=[(.0,-2.5),(.0,-1.62),(.0,-.34),(-.12,-.34),
             (-.12,.06),(.08,.06),(.08,.92),(.0,.92),
             (.0,1.10),(.56,1.10),(.56,.92),(.48,.92),(.48,-.04)]
    finishes=[0,1,1,2,2,1,2,2,2,2,2,1]
    verts,faces,slots=[],[],[]
    for i,p in enumerate(path):
        start=len(verts)
        for x,z in profile:
            verts.append(p+Vector((x,0,z)))
        if not i:
            continue
        for j,slot in enumerate(finishes):
            k=start+j
            a=k-len(profile)
            faces.append((a,k,k+1,a+1))
            slots.append(slot)
    mesh=bpy.data.meshes.new('Far bank retaining edge')
    mesh.from_pydata(verts,[],faces)
    assert not mesh.validate()
    for tint in ((.052,.049,.043),(.24,.232,.206),(.42,.397,.355)):
        mat=bpy.data.materials.new('East retaining stone')
        mat.use_nodes=True
        bsdf=mat.node_tree.nodes['Principled BSDF']
        bsdf.inputs['Base Color'].default_value=(*tint,1)
        bsdf.inputs['Roughness'].default_value=.77
        mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index',slots)
    mesh.update()
    s.collection.objects.link(bpy.data.objects.new('East promenade retaining edge',mesh))
    print('retaining edge',len(path),path[0],path[-1],flush=True)
