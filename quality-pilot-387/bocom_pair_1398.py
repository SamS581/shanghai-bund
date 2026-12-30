"""CP959 BOCOM massing study. Local plan placement and finishes are inferred."""
import bpy
import bmesh
import runpy
from mathutils import Vector
from pathlib import Path


def apply():
    s = bpy.context.scene
    block = s.objects['solid east context 164971470']
    assert len(block.data.polygons)==18 and abs(block.dimensions.z-230.4)<.01
    assert not s.objects.get('BOCOM north')
    block.data = mesh = block.data.copy()
    z0 = min(v.co.z for v in mesh.vertices)
    podium = z0 + 20
    for v in mesh.vertices:
        if v.co.z>0:
            v.co.z = podium
    mesh.update()
    shader = runpy.run_path(str(Path(__file__).with_name('context_glass_1396.py')))['glazing']
    glass = shader('BOCOM steel glass',(.068,.10,.145),.095)
    metal = bpy.data.materials.new('BOCOM silver ribs')
    metal.use_nodes = True
    p = metal.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (.42,.425,.435,1)
    p.inputs['Metallic'].default_value = .45
    p.inputs['Roughness'].default_value = .41
    p.inputs['Emission Color'].default_value = (.23,.22,.19,1)
    p.inputs['Emission Strength'].default_value = .16
    U = Vector((.60,-.80,0))
    V = Vector((.80,.60,0))
    center = Vector((1262,180,0))
    def at(x,y,z):
        return center + x*U + y*V + Vector((0,0,z))
    def shell(name,plan,base,roof,mat):
        vs = [at(x,y,base) for x,y in plan]+[at(x,y,z) for (x,y),z in zip(plan,roof)]
        fs = [(i,(i+1)%4,(i+1)%4+4,i+4) for i in range(4)]
        fs += [(3,2,1,0),(4,5,6,7)]
        m = bpy.data.meshes.new(name)
        m.from_pydata(vs,[],fs)
        m.materials.append(mat)
        uv = m.uv_layers.new(name='Bays')
        for f in list(m.polygons)[:4]:
            a,b = (vs[k] for k in f.vertices[:2])
            count = max(1,round((a-b).length/1.6))
            for k,end in zip(f.loop_indices,(0,1,1,0)):
                v = vs[m.loops[k].vertex_index]
                uv.data[k].uv = (end*count,(v.z-base)/3.95)
        bm = bmesh.new()
        bm.from_mesh(m)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        assert bm.calc_volume(signed=True)>0 and all(e.is_manifold for e in bm.edges)
        bm.to_mesh(m)
        bm.free()
        m.update()
        obj = bpy.data.objects.new(name,m)
        s.collection.objects.link(obj)

    def box(name,a,b,c,d,low,high,mat):
        shell(name,[(a,c),(b,c),(b,d),(a,d)],low,[high]*4,mat)

    # Opposed high points at the inner ends of two tapering wings.
    for side,name,h in [(-1,'north',230.4),(1,'south',197.4)]:
        x,y = side*1.5,side*32.5
        peak = z0+h
        low = peak-25.8
        plan = [(x,-7.9),(y,-4.875),(y,4.875),(x,7.9)]
        shell('BOCOM '+name,plan,podium,[peak,low,low,peak],glass)
        box('BOCOM '+name+' edge',x-.45,x+.45,-8.15,8.15,podium,peak,metal)
        box('BOCOM '+name+' corner',y-.25,y+.25,-5.05,5.05,podium,low,metal)
        # Narrow beam along the slope, instead of filling the triangular glazing.
        beam = [(x,-8.12),(y,-5.10),(y,-4.76),(x,-7.78)]
        vs = [at(u,v,z-t) for t in (1.15,0) for (u,v),z in zip(beam,[peak,low,low,peak])]
        m = bpy.data.meshes.new('Sloped edge')
        m.from_pydata(vs,[],[(i,(i+1)%4,(i+1)%4+4,i+4) for i in range(4)]+[(3,2,1,0),(4,5,6,7)])
        m.materials.append(metal)
        bm = bmesh.new()
        bm.from_mesh(m)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        assert bm.calc_volume(signed=True)>0 and all(e.is_manifold for e in bm.edges)
        bm.to_mesh(m)
        bm.free()
        obj = bpy.data.objects.new('BOCOM '+name+' slope',m)
        s.collection.objects.link(obj)
    box('BOCOM connector',-1.51,1.51,-5,5,podium,z0+163,glass)
