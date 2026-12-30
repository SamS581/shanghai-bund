"""Private CP1414. Refinish SWFC and articulate the Jin Mao upper tiers."""
from pathlib import Path
import runpy
import math
import numpy as np
import bpy


def apply(scene):
    stage=lambda name:runpy.run_path(str(Path(__file__).with_name(name+'.py')))
    mapping=stage('luminaries_1416')
    glazing=stage('context_glass_1396')['glazing']
    def curtain(name,tint,rib):
        mat=glazing(name,tint,rib)
        next(n for n in mat.node_tree.nodes if n.type=='UVMAP').uv_map='IFC Surface'
        return mat
    swfc=curtain('SWFC blue silver glass',(.078,.113,.155),.04)
    jin=curtain('Jin Mao stainless steel',(.118,.133,.146),.14)
    obj=scene.objects['measured upperLandmarks']
    x,y,z=mapping['points'](obj).T
    # Keep the existing opening clear. Its jambs and roof share one
    # continuous floor datum rather than a stretched sky projection.
    mask=(y>-390)&(y<-300)
    assert mask.sum()==30552
    mapping['assign'](obj,mask,np.column_stack(((-y+.09*x)/1.52,z/4.15)),swfc)
    mask=y>=-300
    assert mask.sum()==7584
    mapping['assign'](obj,mask,np.column_stack((-y/1.6,z/3.95)),jin)
    for o in scene.objects:
        if not (o.name.startswith('Jin Mao physical stepped lower tier') or
                o.name=='SWFC physical lower shell'):
            continue
        o.data=o.data.copy()
        p=mapping['points'](o)
        a,b,h=p.T
        is_jin=o.name.startswith('Jin')
        uv=np.column_stack((-b/1.6,h/3.95) if is_jin else ((-b+.09*a)/1.52,h/4.15))
        mapping['assign'](o,np.ones(len(p),dtype=bool),uv,jin if is_jin else swfc)

    # Stepped octagonal flanges wrap the legacy core. Dimensions follow
    # the core envelope in this reconstruction, not construction drawings.
    verts,faces,slots=[],[],[]
    def ring(z0,z1,radius,slot):
        k=len(verts)
        for z_ in (z0,z1):
            for i in range(8):
                t=(i+.5)*math.pi/4
                verts.append((1520.49+radius*math.cos(t),-269.69+radius*math.sin(t),z_))
        for i in range(8):
            j=(i+1)%8
            faces.append((k+i,k+j,k+j+8,k+i+8))
            slots.append(slot)
        faces.extend([tuple(range(k,k+8))[::-1],tuple(range(k+8,k+16))])
        slots.extend([slot]*2)
    for z0,z1,r in ((298,317,21),(317,334,20),(334,349,19),
                                 (349,362,18),(362,373,17),(373,383,15),
                                 (383,392,13),(392,400,10.8),(400,407,8.5),
                                 (407,413,6),(413,418,4)):
        ring(z0,z1,r,0)
        ring(z1-1.6,z1,r+.7,1)
    mesh=bpy.data.meshes.new('Jin Mao stepped flanges')
    mesh.from_pydata(verts,[],faces)
    assert not mesh.validate()
    mesh.materials.append(jin)
    mesh.materials.append(stage('pearl_1415')['finish']('Crown silver',(.27,.29,.31),.48))
    layer=mesh.uv_layers.new(name='IFC Surface')
    for f,slot in zip(mesh.polygons,slots):
        f.material_index=slot
        for loop,k in zip(f.loop_indices,f.vertices):
            p=mesh.vertices[k].co
            layer.data[loop].uv=((-p.y+.4*p.x)/1.6,p.z/3.95)
    mesh.update()
    scene.collection.objects.link(bpy.data.objects.new('Upper stepped flanges',mesh))
