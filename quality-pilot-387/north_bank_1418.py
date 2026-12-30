"""Private CP1414. Repair the convention centre and northern context."""
from pathlib import Path
import math
import runpy
import bpy
import numpy as np
from mathutils import Vector


def apply(scene):
    stage=lambda n:runpy.run_path(str(Path(__file__).with_name(n+'.py')))
    mapper=stage('luminaries_1416')
    pearl=stage('pearl_1415')
    photo=pearl['photo'](scene)
    photo.name='Northern bank observed surfaces'
    gain=next(n for n in photo.node_tree.nodes if n.type=='VECT_MATH')
    gain.inputs[1].default_value=(1.68,1.34,1.14)
    def uv(x,y):
        return ((510+2*x)/5712,1-(2100+2*y)/4284)
    for uid,l,r,L,R,y0,y1 in [('965004722',114,179,93,167,230,392),
                              ('803292747',331,565,325,558,321,401)]:
        obj=scene.objects['solid east context '+uid]
        obj.data=obj.data.copy()
        x,y,z=mapper['points'](obj).T
        a=-(y+208)/(x-52.4)
        t=(a-a.min())/np.ptp(a)
        h=(z-z.min())/np.ptp(z)
        u=(l+(r-l)*t)*h+(L+(R-L)*t)*(1-h)
        mapper['assign'](obj,np.ones(len(x),dtype=bool),np.column_stack(uv(u,y1-h*(y1-y0))),photo)
    # Isolate cylindrical pavilions from the old generic low roof.
    building=scene.objects['solid east context 40778072']
    assert len(building.data.polygons)==38
    building.data=building.data.copy()
    mesh=building.data
    mesh.materials[0]=pearl['finish']('Convention stone',(.163,.158,.147))
    for v in mesh.vertices:
        if v.co.z>0:
            v.co.z=10
    mesh.update()
    shade=stage('context_glass_1396')
    ids='965004738 959649120 164971463 967281056 965004725 165985305 164905211 1467947086'.split()
    ids+=['ovt-f8f16f4f-1fc4-4aa2-9af9-c7e8be656686','ovt-a416266d-80bd-463f-98b1-4163cbb93acf',
          'ovt-84800ab3-2b86-497a-b8f5-790014ea0bd2','ovt-5eb2f382-4625-4514-82b2-174b11b7c2c5']
    blocks=[(uid,1.4+.22*(i%4),3.85+.22*(i%3),(.085+.01*(i%4),.117,.138))
            for i,uid in enumerate(ids)]
    shade['apply'](blocks)
    # Locate the two glass halls at the centres of the existing rounded
    # footprint ends. Clip them where the stone plinth crosses the shell.
    for cx,cy,r in [(613,247,25.4),(540,147,21.5)]:
        front=Vector((52.4-cx,-208-cy,0)).normalized()
        right=Vector((-front.y,front.x,0))
        centre=Vector((cx,cy,10+.42*r))
        verts,faces,coords=[],[],[]
        for j in range(41):
            b=-.46+(math.pi/2+.455)*j/40
            for i in range(96):
                a=i*math.tau/96
                t=math.cos(b)*math.sin(a)
                verts.append(centre+r*(right*t+front*math.cos(b)*math.cos(a)+Vector((0,0,math.sin(b)))))
                coords.append(uv(667+66*t,341-69*math.sin(b)))
                if j:
                    p=j*96+i
                    q=j*96+(i+1)%96
                    faces.append((p-96,q-96,q,p))
        faces.append(tuple(range(3840,3936)))
        m=bpy.data.meshes.new('Conference globe')
        m.from_pydata(verts,[],faces)
        assert not m.validate()
        m.materials.append(photo)
        layer=m.uv_layers.new(name='IFC Surface')
        for face in m.polygons:
            face.use_smooth=True
            for loop,k in zip(face.loop_indices,face.vertices):
                layer.data[loop].uv=coords[k]
        m.update()
        scene.collection.objects.link(bpy.data.objects.new('Glass pavilion',m))
