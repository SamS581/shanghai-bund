"""Bounded stationary photographed facade surfaces from real triangulated
training features. Keep the prior buildings as fallback; transparent
unsupported texels and explicit small outward offset avoid z-fighting.
No complete building or unseen portion claimed."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 results=[]
 for i in (0,1):
  src=R/f'original-corridor-third-west-facade-{i}-textured-private.json'
  if not src.exists():continue
  D=json.load(open(src));lo,hi=D['along'];z0,z1=D['height'];o=np.asarray(D['center']);t=np.asarray(D['tangent']);n=np.asarray(D['normal']);n*=1 if n[0]>0 else -1;nx=int(np.ceil((hi-lo)/.42))+1;ny=int(np.ceil((z1-z0)/.42))+1;S,Y=np.meshgrid(np.linspace(lo,hi,nx),np.linspace(z0,z1,ny));XY=o+S[...,None]*t+n*.06;V=np.concatenate([XY,Y[...,None]],-1).reshape(-1,3)
  m=bpy.data.materials.new(f'2004 third measured western facade supported source {i}');m.use_nodes=True;N,L=m.node_tree.nodes,m.node_tree.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.77;uv=N.new('ShaderNodeUVMap');uv.uv_map='measured third facade UV';im=N.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(R/f'original-corridor-third-west-facade-{i}-atlas-private.jpg'),check_existing=True);im.image.pack();im.extension='CLIP';L.new(uv.outputs[0],im.inputs['Vector']);L.new(im.outputs['Color'],p.inputs['Base Color']);p.inputs['Emission Strength'].default_value=.06;L.new(im.outputs['Color'],p.inputs['Emission Color']);q=N.new('ShaderNodeTexImage');q.image=bpy.data.images.load(str(R/f'original-corridor-third-west-facade-{i}-sky-filtered-mask-private.png'),check_existing=True);q.image.colorspace_settings.name='Non-Color';q.image.pack();q.extension='CLIP';L.new(uv.outputs[0],q.inputs['Vector']);tr=N.new('ShaderNodeBsdfTransparent');mix=N.new('ShaderNodeMixShader');L.new(q.outputs[0],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(p.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],N.get('Material Output').inputs['Surface'])
  a=np.asarray(q.image.pixels[:],dtype=np.float32).reshape(q.image.size[1],q.image.size[0],4)[...,0];ww,hh=q.image.size;F=[]
  for jy in range(ny-1):
   for jx in range(nx-1):
    x0=jx*ww//(nx-1);x1=(jx+1)*ww//(nx-1);y0=jy*hh//(ny-1);y1=(jy+1)*hh//(ny-1)
    if a[y0:max(y0+1,y1),x0:max(x0+1,x1)].max()>.3:F.append([jy*nx+jx,jy*nx+jx+1,(jy+1)*nx+jx+1,(jy+1)*nx+jx])
  mesh=bpy.data.meshes.new(m.name);mesh.from_pydata(V.tolist(),[],F);mesh.update();ob=bpy.data.objects.new(f'2004 third stationary western source facade {i}',mesh);bpy.context.collection.objects.link(ob);mesh.materials.append(m);u=mesh.uv_layers.new(name='measured third facade UV');co=np.stack([(S-lo)/(hi-lo),(Y-z0)/(z1-z0)],-1).reshape(-1,2).astype(np.float32);u.data.foreach_set('uv',co[[l.vertex_index for l in mesh.loops]].ravel());results.append(dict(plane=i,tracks=D['points'],planeMedianResidualM=D['medianResidualM'],faces=len(F),observedAreaM2=D['supportedAreaM2'],observedTexels=D['supportedTexels']))
 bpy.context.view_layer.update();return dict(facades=results,limits='Training reconstructed stationary partial surfaces, no duplicate replacement or full scan claimed. Whole-photo actual visual comparison required.')
