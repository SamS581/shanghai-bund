"""Private CP959. Distant planted edge inferred from the daylight reference."""
import bpy
import bmesh
import random
from math import cos,sin,tau
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def apply(frame):
    scene=bpy.context.scene
    bank=scene.objects['mapped far east land actual bank']
    pts=[bank.matrix_world@v.co for v in bank.data.vertices]
    assert len(pts)==2584
    ground=BVHTree.FromPolygons(pts,[f.vertices[:] for f in bank.data.polygons])
    obstacles=[]
    for o in scene.objects:
        if not o.name.startswith('solid east context ') or o.hide_render:
            continue
        coords=[o.matrix_world@Vector(p) for p in o.bound_box]
        obstacles.append(tuple((min(c),max(c)) for c in zip(*coords))[:2])

    rng=random.Random(1410)
    # Share a coarse icosphere template across lobes but perturb vertices.
    bm=bmesh.new()
    bmesh.ops.create_icosphere(bm,subdivisions=2,radius=1)
    bm.verts.index_update()
    template=[v.co.copy() for v in bm.verts]
    tris=[tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    verts,faces,indices=[],[],[]
    def crown(p,r,index):
        start=len(verts)
        for v in template:
            q=v*rng.uniform(.78,1.12)*r
            q.z*=.88
            verts.append(p+q)
        for tri in tris:
            faces.append(tuple(start+k for k in tri))
            indices.append(index)

    last=None
    count=0
    for edge in pts[::2]:
        if not -705<edge.y<140 or not 400<edge.x<1150:
            continue
        if last is not None and (edge-last).length<rng.uniform(5,9):
            continue
        if rng.random()<.25:
            continue
        p=edge+Vector((rng.uniform(7,18),0,0))
        if any(x-4<p.x<X+4 and y-4<p.y<Y+4 for (x,X),(y,Y) in obstacles):
            continue
        hit=ground.ray_cast(p+Vector((0,0,2)),Vector((0,0,-1)),3)[0]
        if hit is None:
            continue
        last=edge
        count+=1
        height=rng.uniform(6,11.5)
        k=len(verts)
        for z,r in ((-.1,.24),(height,.115)):
            for i in range(6):
                a=tau*i/6
                verts.append(hit+Vector((r*cos(a),r*sin(a),z)))
        for i in range(6):
            j=(i+1)%6
            faces.append((k+i,k+j,k+j+6,k+i+6))
            indices.append(0)
        centre=hit+Vector((0,0,height))
        radius=height*rng.uniform(.36,.52)
        crown(centre,radius,rng.randint(1,3))
        for i in range(6):
            a=tau*i/6+rng.uniform(-.35,.35)
            d=Vector((cos(a),sin(a),rng.uniform(-.65,.65)))
            crown(centre+.75*radius*d,radius*rng.uniform(.44,.75),rng.randint(1,4))
    print('rooted trees',count,flush=True)
    mesh=bpy.data.meshes.new('Distant bank planting')
    mesh.from_pydata(verts,[],faces)
    assert count>20 and not mesh.validate()
    for tint in ((.05,.034,.022),(.028,.046,.032),(.034,.058,.043),
                 (.052,.068,.039),(.074,.079,.047)):
        mat=bpy.data.materials.new('Dusk planting')
        mat.use_nodes=True
        bsdf=mat.node_tree.nodes['Principled BSDF']
        bsdf.inputs['Base Color'].default_value=(*tint,1)
        bsdf.inputs['Roughness'].default_value=.82
        mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index',indices)
    mesh.update()
    scene.collection.objects.link(bpy.data.objects.new('Southern bank grove',mesh))
