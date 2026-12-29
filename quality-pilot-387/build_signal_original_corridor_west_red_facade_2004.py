"""Stationary landmark-supported physical brick surfaces, with separate
source-supported material masks. Source holes are intentionally transparent.
No geometry outside the two bounded facade surfaces is represented here."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
    ins=[]
    for name in ('front','side'):
        prefix=f'original-corridor-west-red-{name}'
        D=json.load(open(R/f'{prefix}-textured-private.json'));o=np.asarray(D['center']);t=np.asarray(D['tangent']);lo,hi=D['along'];z0,z1=D['height']
        key=f'2004 original measured west brick {name}'
        mat=bpy.data.materials.new(key);mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.86
        UV=N.new('ShaderNodeUVMap');UV.uv_map='source facade physical UV'
        Im=N.new('ShaderNodeTexImage');Im.image=bpy.data.images.load(str(R/f'{prefix}-atlas-private.jpg'),check_existing=True);Im.image.pack();Im.extension='CLIP';L.new(UV.outputs[0],Im.inputs[0]);L.new(Im.outputs['Color'],p.inputs['Base Color'])
        M=N.new('ShaderNodeTexImage');M.image=bpy.data.images.load(str(R/f'{prefix}-mask-private.png'),check_existing=True);M.image.colorspace_settings.name='Non-Color';M.image.pack();M.extension='CLIP';L.new(UV.outputs[0],M.inputs[0])
        tr=N.new('ShaderNodeBsdfTransparent');mix=N.new('ShaderNodeMixShader');L.new(M.outputs['Color'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(p.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],N.get('Material Output').inputs['Surface'])
        nx=int(np.ceil((hi-lo)/.45))+1;ny=int(np.ceil((z1-z0)/.45))+1;S,Z=np.meshgrid(np.linspace(lo,hi,nx),np.linspace(z0,z1,ny));XY=o+S[...,None]*t;V=np.concatenate([XY,Z[...,None]],-1).reshape(-1,3)
        w,h=M.image.size;Q=np.asarray(M.image.pixels[:],dtype=float).reshape(h,w,4)[...,0];F=[]
        for y in range(ny-1):
            for x in range(nx-1):
                a0=x*w//(nx-1);a1=(x+1)*w//(nx-1);b0=y*h//(ny-1);b1=(y+1)*h//(ny-1)
                if np.max(Q[b0:max(b0+1,b1),a0:max(a0+1,a1)])>.3:F.append((y*nx+x,y*nx+x+1,(y+1)*nx+x+1,(y+1)*nx+x))
        mesh=bpy.data.meshes.new(key);mesh.from_pydata(V.tolist(),[],F);mesh.update();obj=bpy.data.objects.new(key,mesh);bpy.context.collection.objects.link(obj);mesh.materials.append(mat)
        U=mesh.uv_layers.new(name='source facade physical UV');coords=np.stack([(S-lo)/(hi-lo),(Z-z0)/(z1-z0)],-1).reshape(-1,2).astype(np.float32);U.data.foreach_set('uv',coords[[l.vertex_index for l in mesh.loops]].ravel())
        ins.append(dict(name=name,faces=len(F),texels=D['supportedTexels'],support=D['supportedFraction'],planeMedianResidualM=D['medianResidualM']))
    bpy.context.view_layer.update()
    return dict(surfaces=ins,limits='Source-supported stationary red-brick front and side; incomplete base and roof, no global scene replacement.')
