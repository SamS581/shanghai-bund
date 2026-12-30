"""Private CP1414. Rebuild the Pearl superstructure around its existing axis."""
import bpy
import math
from mathutils import Vector
from pathlib import Path
import runpy


def finish(name,colour,metal=.12):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    shader=mat.node_tree.nodes['Principled BSDF']
    shader.inputs['Base Color'].default_value=(*colour,1)
    shader.inputs['Metallic'].default_value=metal
    shader.inputs['Roughness'].default_value=.36
    shader.inputs['Emission Color'].default_value=(*colour,1)
    shader.inputs['Emission Strength'].default_value=.18
    return mat


def photo(scene):
    image=bpy.data.images['4236.jpg']
    assert image.packed_file and tuple(image.size)==(5712,4284)
    make=runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish']
    return make(image)


def apply(scene):
    old=scene.objects['measured pearlLandmark']
    assert len(old.data.vertices)==53984 and not old.hide_render
    box=[old.matrix_world@Vector(v) for v in old.bound_box]
    centre=sum(box,Vector())/8
    centre.z=0
    assert (centre-Vector((883.49,251.70,0))).length<.1
    front=Vector((52.4,-208,0))-centre
    front.normalize()
    right=Vector((-front.y,front.x,0))
    up=Vector((0,0,1))
    glass=photo(scene)
    glass.name='Pearl observed lattice'
    scale=next(n for n in glass.node_tree.nodes if n.type=='VECT_MATH')
    scale.inputs[1].default_value=(2.18,1.34,1.45)
    mats=[glass,finish('Pearl concrete',(.23,.232,.235)),
          finish('Pearl deck trim',(.33,.31,.29),.56),
          finish('Pearl recessed glass',(.055,.059,.079),.45),
          finish('Pearl spire steel',(.19,.192,.21),.55)]
    vertices,faces,slots,coords=[],[],[],[]
    # Each profile is a meridian of a separate solid. The photo projection
    # follows the local circular cross-section and stays fixed on translation.
    def lathe(profile,slot,offset=Vector(),n=48,project=None):
        for j,(z,r) in enumerate(profile):
            k=len(vertices)
            for i in range(n):
                a=math.tau*i/n
                x=r*math.sin(a)
                vertices.append(centre+offset+z*up+x*right+r*math.cos(a)*front)
                coords.append(project(x,z) if project else (0,0))
                if j:
                    p,q=k+i,k+(i+1)%n
                    faces.append((p-n,q-n,q,p))
                    slots.append(slot)
        for k,sign in ((len(vertices)-n*len(profile),-1),(len(vertices)-n,1)):
            faces.append(tuple(range(k,k+n))[::sign])
            slots.append(slot)

    def drum(z,h,r,slot,offset=Vector(),n=48):
        lathe([(z-h/2,r),(z+h/2,r)],slot,offset,n)

    # Clear breaks between the three primary legs and five inset pods.
    for angle in (0,2*math.pi/3,4*math.pi/3):
        off=8.75*(math.cos(angle)*front+math.sin(angle)*right)
        drum(185,166,4.52,1,off)
    for z in (144,165,186,207,228):
        offset=front*8.75
        lathe([(z-6.6,3.8),(z-4.1,5.25),(z-2.8,5.9),
               (z+2.8,5.9),(z+4.1,5.25),(z+6.6,3.8)],1,offset)
        drum(z,3.1,6.1,3,offset)
        for dz in (-1.9,1.9):
            drum(z+dz,.75,6.25,2,offset)
    for z,r,cx,cy,rx,ry in [(95.19,24,155,933,124,111),
                              (273,21.1,184,105,107,99)]:
        def uv(x,h):
            t=(z-h)/r
            return ((1440+cx+rx*x/r-t*4)/5712,1-(1620+cy+ry*t)/4284)
        angles=[math.pi*(j/54-.5) for j in range(55)]
        lathe([(z+r*math.sin(a),max(.01,r*math.cos(a))) for a in angles],0,n=96,project=uv)
    for z,r in [(119,6.4),(122,6.1),(253,9.3),(255,12.4),(257,14.4)]:
        drum(z,1.8,r,2)
    lathe([(291,5.5),(305,4.55),(331,4.4),(351,2.7),(379,2.1),
           (407,1.32),(436,.8),(451.18,.43)],4)
    for z,r in [(305,5.55),(331,5.05),(348,4.4),(376,3.5),(404,2.5)]:
        drum(z,1.1,r,2)
    for z in range(307,331,2):
        drum(z,.26,4.74,2)
    lathe([(332,4.6),(334,6.5),(337,7.2),(341,7.1),(344,6.1),(347,3.4)],3)
    for z in (336,339,342):
        drum(z,.55,7.22,2)
    mesh=bpy.data.meshes.new('Pearl structural profiles')
    mesh.from_pydata(vertices,[],faces)
    assert not mesh.validate()
    for mat in mats:
        mesh.materials.append(mat)
    layer=mesh.uv_layers.new(name='IFC Surface')
    for f,slot in zip(mesh.polygons,slots):
        f.material_index=slot
        f.use_smooth=len(f.vertices)==4
        if slot==0:
            for loop,k in zip(f.loop_indices,f.vertices):
                layer.data[loop].uv=coords[k]
    mesh.update()
    scene.collection.objects.link(bpy.data.objects.new('Pearl tower CP1415',mesh))
    for support in scene.objects:
        if support.name.startswith("Pearl support pier"):
            support.data=support.data.copy()
            support.data.materials.clear()
            support.data.materials.append(mats[1])
    old.hide_render=True
    old.hide_set(True)
