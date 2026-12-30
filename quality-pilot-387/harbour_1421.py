"""Private CP1414. Northern setback roof and daylight material balance."""
import bpy
import math
from mathutils import Vector
from pathlib import Path
import runpy


def apply(scene):
    stage=lambda n:runpy.run_path(str(Path(__file__).with_name(n+'.py')))
    make=stage('pearl_1415')['finish']
    obj=scene.objects['solid east context 965004722']
    points=[obj.matrix_world@v.co for v in obj.data.vertices]
    roof=max(p.z for p in points)
    assert abs(roof-103.1)<.01
    cx,cy=728.5,345
    verts,faces,slots=[],[],[]
    def section(z0,z1,a,b,material,n=4):
        k=len(verts)
        for z,r in ((z0,a),(z1,b)):
            for j in range(n):
                theta=math.tau*(j+.5)/n+.078
                verts.append((cx+r*math.cos(theta),cy+r*math.sin(theta),roof+z))
        for j in range(n):
            t=(j+1)%n
            faces.append((k+j,k+t,k+t+n,k+j+n))
            slots.append(material)
        faces.append(tuple(range(k+n,k+n*2)))
        slots.append(material)
    section(-.2,12,16,15,0)
    section(12,13,15.3,15.3,1)
    section(13,20,12,12,0)
    section(20,26,12,3,1)
    section(26,41,1.3,.3,1,12)
    for z in (4,8,16):
        r=16-z/12 if z<12 else 12.2
        section(z,z+.42,r,r,1)
    m=bpy.data.meshes.new('Northern tower roof tiers')
    m.from_pydata(verts,[],faces)
    assert not m.validate()
    m.materials.append(make('Slate roof glass',(.048,.078,.115),.34))
    m.materials.append(make('Tower steel',(.18,.196,.206),.58))
    m.polygons.foreach_set('material_index',slots)
    m.update()
    scene.collection.objects.link(bpy.data.objects.new('Harbour setback roof',m))


def balance(scene):
    # Remove the CP1390 warm dusk gain only from the relevant observation.
    targets=set()
    for obj in scene.objects:
        if obj.type=='MESH':
            targets.update(m for m in obj.data.materials if m and m.use_nodes)
    count=0
    for m in targets:
        nodes=m.node_tree.nodes
        if not any(n.type=='TEX_IMAGE' and n.image and n.image.name=='4236.jpg' for n in nodes):
            continue
        for n in nodes:
            if n.type!='VECT_MATH' or n.operation!='MULTIPLY' or n.inputs[1].is_linked:
                continue
            if (Vector(n.inputs[1].default_value)-Vector((1.95,1.26,1.05))).length<.001:
                n.inputs[1].default_value=(1.03,1.01,1.)
                count+=1
    print('daylight finishes',count,flush=True)
