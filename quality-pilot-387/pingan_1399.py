"""CP959 Ping An trial. Nominal heights from project supplier Kangli Stone.
https://www.kanglistone.com/index.php/Case/show/l/en/id/112.html
"""
import bpy
import bmesh
from math import sin, cos, pi
from mathutils import Vector
from pathlib import Path
import runpy


def apply(source):
    s = bpy.context.scene
    podium = s.objects['solid east context 520990201']
    assert len(podium.data.polygons)==17 and 38<podium.dimensions.z<40
    assert not s.objects.get('Ping An stone shaft')
    pts = [podium.matrix_world @ v.co for v in podium.data.vertices]
    low = min(v.z for v in pts)
    deck = max(v.z for v in pts)-low
    center = Vector((1128,202,low))
    u = Vector((.684,.73,0)).normalized()
    v = Vector((-u.y,u.x,0))
    def at(x,y,z):
        return center+x*u+y*v+Vector((0,0,z))

    def finish(name,col,metal):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        shader = m.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = (*col,1)
        shader.inputs['Roughness'].default_value = .38
        shader.inputs['Metallic'].default_value = metal
        shader.inputs['Emission Color'].default_value = (*col,1)
        shader.inputs['Emission Strength'].default_value = .18
        return m

    stone = finish('Limestone',(.38,.348,.306),.08)
    bronze = finish('Dome ribs',(.19,.17,.136),.56)
    dark = finish('Blue metal',(.043,.066,.094),.58)
    tex = bpy.data.images.load(source,check_existing=True)
    assert tuple(tex.size)==(5712,4284)
    front = runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish'](tex)

    def solid(name,verts,faces,material):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts,[],faces)
        mesh.materials.append(material)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True)>0
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name,mesh)
        s.collection.objects.link(obj)
        return mesh

    def box(name,x,y,w,d,a,b,material):
        verts = [at(x+i*w/2,y+j*d/2,h) for h in (a,b)
                 for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        faces = [(i,(i+1)%4,(i+1)%4+4,i+4) for i in range(4)]
        return solid(name,verts,faces+[(3,2,1,0),(4,5,6,7)],material)

    for node in front.node_tree.nodes:
        if node.type=='VECT_MATH' and node.operation=='MULTIPLY':
            node.inputs[1].default_value=(1.12,.94,.9)
    shaft = box('Ping An stone shaft',0,0,57,39,deck,170,stone)
    shaft.materials.append(front)
    uv = shaft.uv_layers.new(name='IFC Surface')
    for face in list(shaft.polygons)[:4]:
        face.material_index = 1
        for index in face.loop_indices:
            k = shaft.loops[index].vertex_index
            end = k%4 == (face.index+1)%4
            if face.index == 3:
                x = 292 if end else 181
                y = 468 if k<4 else (244 if end else 222)
            else:
                x = 169 if end else 82
                y = 462 if k<4 else (219 if end else 233)
            uv.data[index].uv = ((1770+x)/5712,1-(2150+y)/4284)
    shaft.update()
    for x in [-28.25,28.25]:
        for y in [-19.25,19.25]:
            box('Stone corner',x,y,1.45,1.45,deck,170.6,stone)
    for z in (55,93,131,164,169.5):
        box('Stone ledge',0,0,58,40,z,z+.76,stone)

    def lathe(name,profile,mat):
        n = 80
        verts = [at(r*cos(2*pi*i/n),r*sin(2*pi*i/n),z) for r,z in profile for i in range(n)]
        faces = []
        for j in range(len(profile)-1):
            for i in range(n):
                a,b = j*n+i,j*n+(i+1)%n
                faces.append((a,b,b+n,a+n))
        faces.extend([tuple(reversed(range(n))),tuple(range(len(verts)-n,len(verts)))])
        mesh = solid(name,verts,faces,mat)
        for f in list(mesh.polygons)[:-2]:
            f.use_smooth = True

    lathe('Drum',[(16,170),(16,179)],dark)
    lathe('Drum cornice',[(17,178),(17.6,179),(17.6,179.65),(16.4,180)],stone)
    for i in range(32):
        a = 2*pi*i/32
        box('Drum pilaster',16*cos(a),16*sin(a),.86,.86,170,178,stone)
    profile = [(16.2*cos(i*pi/36),179.6+20*sin(i*pi/36)) for i in range(17)]
    lathe('Ping An dome',profile,dark)
    curve = bpy.data.curves.new('Dome seams','CURVE')
    curve.dimensions='3D'
    curve.bevel_depth=.14
    curve.bevel_resolution=1
    curve.materials.append(bronze)
    for i in range(24):
        a=2*pi*i/24
        spline=curve.splines.new('POLY')
        spline.points.add(len(profile)-1)
        for point,(radius,z) in zip(spline.points,profile):
            point.co=(*at(radius*cos(a),radius*sin(a),z),1)
    s.collection.objects.link(bpy.data.objects.new('Dome seams',curve))
    lathe('Dome finial',[(2.95,199.2),(2.95,200.4),(2.15,202.3),(.68,203)],bronze)
    assert abs(max(p.co.z for p in s.objects['Dome finial'].data.vertices)-low-203)<.001
