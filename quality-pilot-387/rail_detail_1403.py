"""Private study of end bearings and cable fittings on the CP1401 sector."""
from pathlib import Path
import runpy
import sys
import bpy
from mathutils import Vector
from math import sin, cos, tau


def stage(name):
    return runpy.run_path(str(Path(__file__).with_name(name+'.py')))


def mean(points):
    return sum(points,Vector())/len(points)


def apply(scene):
    stage('quay_1402')['apply'](scene,thin=True)
    along=Vector((-.3111,1,.00165)).normalized()
    across=Vector((1,.3111,0)).normalized()
    up=across.cross(along)
    piers=[]
    # Extend only the landward face and the top. Keep the footing datum
    # and river face, and seat the coping directly on the shaft.
    for suffix in ('','.001'):
        shaft=scene.objects['measured granite pier'+suffix]
        cap=scene.objects['pier cap'+suffix]
        centre=mean([shaft.matrix_world@v.co for v in shaft.data.vertices])
        piers.append(centre)
        base=-.731+.00165*(centre.y+197)+.084
        for o in (shaft,cap):
            o.data=o.data.copy()
            inv=o.matrix_world.inverted()
            coords=[o.matrix_world@v.co for v in o.data.vertices]
            assert len(coords)==8
            low=min(p.z for p in coords)
            for v,p in zip(o.data.vertices,coords):
                if (p-centre).dot(across)<0:
                    p-=across*.23
                if o==cap:
                    p.z=base+p.z-low
                elif p.z>centre.z:
                    p.z=base
                v.co=inv@p
            o.data.update()
            if not any(m.type=='BEVEL' for m in o.modifiers):
                bevel=o.modifiers.new('Stone arris','BEVEL')
                bevel.width=.004/max(o.scale)
                bevel.segments=3

    for name in ['solid continuous rail cap']+['steel tension wire '+str(i) for i in range(8)]:
        mesh=scene.objects[name].data
        for face in mesh.polygons:
            if -212<mesh.vertices[face.vertices[0]].co.y<-194:
                face.use_smooth=True
        mesh.update()

    # Turned cable bushings with a raised shoulder each side of the post.
    vertices,faces=[],[]
    def fitting(c):
        rings=[(-.059,.0075),(-.055,.011),(-.041,.011),(-.040,.015),
               (.040,.015),(.041,.011),(.055,.011),(.059,.0075)]
        for j,(d,r) in enumerate(rings):
            k=len(vertices)
            for i in range(12):
                a=tau*i/12
                vertices.append(c+along*d+r*(across*cos(a)+up*sin(a)))
                if j:
                    x,y=k+i,k+(i+1)%12
                    faces.append((x-12,x,y,y-12))
    count=0
    for o in list(scene.objects):
        if not o.name.startswith('leaning steel post'):
            continue
        coords=[o.matrix_world@v.co for v in o.data.vertices]
        a,b=mean(coords[:8]),mean(coords[8:])
        if not -212<min(a.y,b.y) or max(a.y,b.y)>-194:
            continue
        if any(abs((b-p).dot(along))<.74 for p in piers):
            o.hide_render=True
            o.hide_set(True)
            print('replaced by stone',o.name,flush=True)
            continue
        for i in range(8):
            c=a.lerp(b,(1.02-(.774-.089*i))/(1.02-.015))
            fitting(c)
            count+=1
    mesh=bpy.data.meshes.new('Cable seats')
    mesh.from_pydata(vertices,[],faces)
    assert count and not mesh.validate()
    mesh.update()
    obj=bpy.data.objects.new('CP1403 cable seats',mesh)
    scene.collection.objects.link(obj)
    metal=scene.objects['solid continuous rail cap'].active_material.copy()
    bsdf=metal.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value=.28
    bsdf.inputs['Base Color'].default_value=(.105,.111,.117,1)
    mesh.materials.append(metal)
    print('Cable seats',count,flush=True)


if __name__=='__main__':
    driver=stage('walk_eye_1401')
    frame,dest=[Path(x).resolve() for x in sys.argv[sys.argv.index('--')+1:]]
    dest.mkdir(exist_ok=False)
    s=driver['prepare'](frame)
    track=driver['stations'](s)
    apply(s)
    for i in (0,48,24):
        driver['render'](s,track[i],dest/f'eye{i}.png')
