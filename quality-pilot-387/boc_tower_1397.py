"""Opt-in CP959 correction only. Roof datum: Nikken Sekkei, Shanghai Bank of China.
https://www.nikken.co.jp/en/projects/office/bank_of_china_tower_shanghai.html
Plan from data/bund-osm.json, © OpenStreetMap contributors, ODbL.
"""
from math import cos, sin, tau
from pathlib import Path
import runpy
import bpy
import bmesh
from mathutils import Vector


def apply(source):
    scene = bpy.context.scene
    podium = scene.objects['solid east context 164957811']
    proxy = scene.objects['solid east context inferred-gap-4']
    assert not proxy.hide_render and not podium.hide_render
    assert abs(podium.dimensions.z-22.2)<.01 and abs(proxy.dimensions.z-178.156)<.01
    assert not scene.objects.get('BOC upper drum')
    coords = [podium.matrix_world @ v.co for v in podium.data.vertices]
    base = min(v.z for v in coords)
    deck = max(v.z for v in coords)
    top = base + 226.1
    center = Vector((1216.425,93.835,0))
    axis = Vector((68.06,-32.51,0)).normalized()
    # Plan ring goes from (1264.24,106.34) to (1196.18,138.85).
    across = Vector((-axis.y,axis.x,0))
    for p in coords:
        assert abs(abs((p-center).dot(axis))-37.71)<.1
        assert abs(abs((p-center).dot(across))-31.89)<.1

    def pos(x,y,z):
        return center + axis*x + across*y + Vector((0,0,z))

    def mesh_object(name, verts, faces, material):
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
        scene.collection.objects.link(obj)
        return mesh

    def metal(name, color):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = (*color,1)
        shader.inputs['Metallic'].default_value = .52
        shader.inputs['Roughness'].default_value = .39
        return mat

    dark = metal('BOC steel',(.075,.105,.135))
    trim = metal('BOC silver',(.35,.38,.395))
    image = bpy.data.images.load(source,check_existing=True)
    assert tuple(image.size)==(5712,4284)
    glass = runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish'](image)
    glass.name = 'BOC upper glazing'
    count = 80
    def drum(name,rx,ry,levels,material):
        verts = [pos(rx*cos(i*tau/count),ry*sin(i*tau/count),z) for z in levels for i in range(count)]
        faces = []
        for layer in range(len(levels)-1):
            for i in range(count):
                a,b = layer*count+i,layer*count+(i+1)%count
                faces.append((a,b,b+count,a+count))
        faces.extend([tuple(reversed(range(count))),tuple(range(len(verts)-count,len(verts)))])
        return mesh_object(name,verts,faces,material)

    # Fixed surface UVs. Only the visible crown is lettered.
    rows = [220,156,369,152,108]
    levels = [deck,top-156,top-100,top-17,top-1]
    mesh = drum('BOC upper drum',15.4,21.1,levels,glass)
    uv = mesh.uv_layers.new(name='IFC Surface')
    right = Vector((.252,-.968,0)).normalized()
    for face in mesh.polygons:
        if len(face.vertices)!=4:
            continue
        face.use_smooth = True
        for idx in face.loop_indices:
            vi = mesh.loops[idx].vertex_index
            p = mesh.vertices[vi].co
            t = max(-1,min(1,(p-center).dot(right)/18.8))
            uv.data[idx].uv = ((2210+154+55*t)/5712,1-(2110+rows[vi//count])/4284)
    mesh.update()
    drum('BOC projecting cornice',16.6,22.2,[top-1.35,top],dark)
    drum('BOC silver reveal',15.55,21.25,[top-15,top-14.45],trim)

    # Lower folded shoulders: a separate skin around the shaft, with vertical fins.
    ring = [(-22,-22),(22,-22),(22,22),(-22,22)]
    outline = []
    for i,(x,y) in enumerate(ring):
        xx,yy = ring[(i+1)%4]
        for j in range(20):
            t = j/20
            outline.append((x+(xx-x)*t,y+(yy-y)*t,top-101-47*(1-abs(2*t-1))))
    n = len(outline)
    verts = [pos(x,y,deck) for x,y,z in outline]+[pos(x,y,z) for x,y,z in outline]
    faces = [(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    # Inward returns avoid capping through the cylinder.
    verts.extend([pos(.52*x,.52*y,z) for x,y,z in outline])
    verts.extend([pos(.52*x,.52*y,deck) for x,y,z in outline])
    for k in (1,2,3):
        for i in range(n):
            j = (i+1)%n
            a,b = k*n,((k+1)%4)*n
            faces.append((a+i,a+j,b+j,b+i))
    mesh_object('BOC folded shoulders',verts,faces,dark)
    fins,quads = [],[]
    for x,y,z in outline:
        a=len(fins)
        for h in (deck,z):
            fins.extend(pos(x+dx,y+dy,h) for dx,dy in [(-.17,-.17),(.17,-.17),(.17,.17),(-.17,.17)])
        quads.extend((a+i,a+(i+1)%4,a+4+(i+1)%4,a+4+i) for i in range(4))
        quads.extend([(a+3,a+2,a+1,a),(a+4,a+5,a+6,a+7)])
    mesh_object('BOC vertical ribs',fins,quads,trim)
    proxy.hide_render = True
    print('BOC verified roof above base',top-base,'podium top',deck,flush=True)
