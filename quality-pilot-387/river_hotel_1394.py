"""CP959-only River Wing trial after CP1393. Private imagery required."""
import bpy
import bmesh
import runpy
from pathlib import Path
from mathutils import Vector


def apply(source):
    scene = bpy.context.scene
    obj = scene.objects['solid east context 281580982']
    legacy = scene.objects['measured eastFacadeLandmarks']
    assert len(obj.data.vertices) == 30 and abs(obj.dimensions.z-166.5)<.01
    assert len(legacy.data.polygons) == 1418
    bm = bmesh.new()
    bm.from_mesh(legacy.data)
    remove = []
    for f in bm.faces:
        x,y,z = legacy.matrix_world @ f.calc_center_median()
        if 735<x<790 and -252<y<-194 and 23<z<109:
            remove.append(f)
    assert len(remove)==424
    bmesh.ops.delete(bm,geom=remove,context='FACES')
    legacy.data = legacy.data.copy()
    bm.to_mesh(legacy.data)
    bm.free()
    legacy.data.update()

    image = bpy.data.images.load(source,check_existing=True)
    assert tuple(image.size) == (5712,4284)
    finish = runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish']
    walls = finish(image)
    walls.name = 'River hotel bays'
    mesh = obj.data = obj.data.copy()
    mesh.materials.append(walls)
    bottom = min(v.co.z for v in mesh.vertices)
    # Estimated overall height 28 levels x 3.7 m, including 8 m crown.
    top = bottom + 95.6
    for v in mesh.vertices:
        if v.co.z>0:
            v.co.z = top
    uv = mesh.uv_layers.new(name='IFC Surface')
    for i,quad in enumerate([[(84,362),(267,362),(253,123),(67,150)],
                             [(310,531),(402,529),(362,132),(266,121)]]):
        face = mesh.polygons[i]
        face.material_index = len(mesh.materials)-1
        for loop,(x,y) in zip(face.loop_indices,quad):
            uv.data[loop].uv = ((3680+x)/5712,1-(2300+y)/4284)
    mesh.update()
    # Inset hipped mechanical crown, following local plan axes.
    a,b,c = [mesh.vertices[i*4].co.copy() for i in range(3)]
    u,v = (a-b).normalized(), (c-b).normalized()
    corners = [(0,0),(0,1),(1,1),(1,0)]
    verts = []
    for z,lo,hi in [(0,.07,.93),(3,.07,.93),(8,.2,.8)]:
        for i,j in corners:
            verts.append(b+Vector((0,0,top+z-bottom))+
                         u*((a-b).length*(lo if i==0 else hi))+
                         v*((c-b).length*(lo if j==0 else hi)))
    faces = [(k+i,k+(i+1)%4,k+4+(i+1)%4,k+4+i) for k in (0,4) for i in range(4)]
    faces.extend([(8,9,10,11),(3,2,1,0)])
    cap = bpy.data.meshes.new('Inset river hotel crown')
    cap.from_pydata(verts,[],faces)
    material = bpy.data.materials.new('Dark bronze cladding')
    material.use_nodes = True
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(.087,.065,.053,1)
    shader.inputs['Metallic'].default_value=.42
    shader.inputs['Roughness'].default_value=.52
    cap.materials.append(material)
    bm = bmesh.new()
    bm.from_mesh(cap)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True)>0
    bm.to_mesh(cap)
    bm.free()
    cap.update()
    crown = bpy.data.objects.new(cap.name,cap)
    scene.collection.objects.link(crown)
    crown.matrix_world = obj.matrix_world.copy()
