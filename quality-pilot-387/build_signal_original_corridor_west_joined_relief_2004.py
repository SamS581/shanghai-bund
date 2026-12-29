"""Measured-support vertical façade surface; two native texture tiles and
masked unsupported holes. Not an image at infinity or camera-following layer.
Prior modeled scene is not removed or globally replaced."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-west-joined-relief-tiles-private.json'));o=np.asarray(D['center']);t=np.asarray(D['tangent']);loz,hiz=D['height'];result=[]
 for q in D['tiles']:
  i=q['tile'];mat=bpy.data.materials.new('2004 original measured west relief facade photographic material '+str(i));mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.79;uv=N.new('ShaderNodeUVMap');uv.uv_map='source facade physical UV';I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/f'original-corridor-west-joined-relief-tile-{i}-private.jpg'),check_existing=True);I.image.pack();I.extension='CLIP';L.new(uv.outputs[0],I.inputs[0]);Q=N.new('ShaderNodeTexImage');Q.image=bpy.data.images.load(str(R/f'original-corridor-west-joined-relief-tile-{i}-mask-private.png'),check_existing=True);Q.image.colorspace_settings.name='Non-Color';Q.image.pack();Q.extension='CLIP';L.new(uv.outputs[0],Q.inputs[0]);L.new(I.outputs['Color'],p.inputs['Base Color'])
  # Transparent shader for unobserved holes, actual physical plane remains
  # stationary and participates in scene depth where source-supported.
  tr=N.new('ShaderNodeBsdfTransparent');mix=N.new('ShaderNodeMixShader');L.new(Q.outputs['Color'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(p.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],N.get('Material Output').inputs['Surface'])
  low,hi=q['along'];nx=int(np.ceil((hi-low)/.45))+1;ny=int(np.ceil((hiz-loz)/.45))+1;S,Y=np.meshgrid(np.linspace(low,hi,nx),np.linspace(loz,hiz,ny));G=np.load(R/'original-corridor-west-joined-relief-private.npz');gx=G['x'];gy=G['z'];g=G['offset'];xx=S[0];yy=Y[:,0];h1=np.stack([np.interp(xx,gx,row)for row in g],axis=0);offset=np.stack([np.interp(yy,gy,h1[:,j])for j in range(len(xx))],axis=1);XY=o+S[...,None]*t+offset[...,None]*np.asarray(D['normal']);V=np.concatenate([XY,Y[...,None]],-1).reshape(-1,3)
  # Only cells with some physical texture support are rendered. Within
  # included cells the mask retains source holes exactly.
  mask=np.asarray(Q.image.pixels[:],dtype=float).reshape(Q.image.size[1],Q.image.size[0],4)[...,0]
  ww,hh=Q.image.size;F=[]
  for y in range(ny-1):
   for x in range(nx-1):
    a0=x*ww//(nx-1);a1=(x+1)*ww//(nx-1);b0=y*hh//(ny-1);b1=(y+1)*hh//(ny-1)
    if np.max(mask[b0:max(b0+1,b1),a0:max(a0+1,a1)])>.3:F.append((y*nx+x,y*nx+x+1,(y+1)*nx+x+1,(y+1)*nx+x))
  m=bpy.data.meshes.new(mat.name);m.from_pydata(V.tolist(),[],F);m.update();obj=bpy.data.objects.new('2004 original recovered physical joined west relief facade tile '+str(i),m);bpy.context.collection.objects.link(obj);m.materials.append(mat);U=m.uv_layers.new(name='source facade physical UV');coords=np.stack([(S-low)/(hi-low),(Y-loz)/(hiz-loz)],-1).reshape(-1,2).astype(np.float32);U.data.foreach_set('uv',coords[[l.vertex_index for l in m.loops]].ravel());result.append(dict(tile=i,faces=len(F),texels=q['supportedPixels']))
 bpy.context.view_layer.update();return dict(supportedTracks=D['points'],planeMedianResidualM=D['medianResidualM'],tiles=result,limits=D['limits'])
