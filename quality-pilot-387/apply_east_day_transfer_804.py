"""Optional native daylight radiance on EXISTING fixed 3D surfaces, from
measured stereo depth; leave existing physical city elsewhere. Never cut old geometry; only transfer colors where a
surface point is inside the actual candidate mask
and its forward depth is near the bounded constructed depth. Day only.
No viewer-dependent geometry or color. Experimental."""
import bpy,json,numpy as np
from pathlib import Path
def install_day_proxy_804():
 p=Path.cwd()/'quality-pilot-387/day-east-798';d=json.load(open(p/'manual-calibration-800-private.json'));C=np.asarray(d['C']);R=np.asarray(d['R']);K=np.asarray(d['K']);W,H=d['size'];q=np.load(p/'day-801-mesh-private.npz')
 mat=bpy.data.materials.new('801 fixed licensed day source radiance');mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');trans=n.new('ShaderNodeBsdfTransparent');em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;tex=n.new('ShaderNodeTexImage');im=bpy.data.images.load(str(p/'day-801-rgba.webp'),check_existing=True);im.colorspace_settings.name='sRGB';tex.image=im;tex.extension='CLIP';uv=n.new('ShaderNodeUVMap');uv.uv_map='PhotoUV';l.new(uv.outputs[0],tex.inputs[0]);l.new(tex.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(tex.outputs['Alpha'],mix.inputs[0]);l.new(trans.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 V=q['positions'];mesh=bpy.data.meshes.new('801 measured-region depth proxy');mesh.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],-1).tolist(),[],q['triangles'].tolist());mesh.update();o=bpy.data.objects.new('801 fixed day depth proxy',mesh);bpy.context.collection.objects.link(o);mesh.materials.append(mat);uv=mesh.uv_layers.new(name='PhotoUV');i=np.empty(len(mesh.loops),dtype='i4');mesh.loops.foreach_get('vertex_index',i);uv.data.foreach_set('uv',q['uv'][i].ravel());o.hide_render=True
 depth=bpy.data.images.load(str(p/'day-801-depth16.png'),check_existing=True);depth.colorspace_settings.name='Non-Color';mask=bpy.data.images.load(str(p/'day-801-mask.png'),check_existing=True);mask.colorspace_settings.name='Non-Color'
 def sc(n,l,op,a,b=None):
  q=n.new('ShaderNodeMath');q.operation=op
  for j,v in enumerate((a,b)):
   if v is None:continue
   if isinstance(v,(int,float)):q.inputs[j].default_value=float(v)
   else:l.new(v,q.inputs[j])
  return q.outputs[0]
 def image_node(n,l,img,uv):
  t=n.new('ShaderNodeTexImage');t.image=img;t.extension='CLIP';t.interpolation='Closest';l.new(uv,t.inputs[0]);return t
 flags=[]
 for ma in bpy.data.materials:
  if not (ma.name.startswith('407 east day ') or ma.name.startswith('east day ') or ma.name.startswith('southern physical day ')) or not ma.use_nodes:continue
  n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket
  geo=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=(float(C[0]),float(-C[2]),float(C[1]));Q=[]
  for rr in R:
   dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=(float(rr[0]),float(-rr[2]),float(rr[1]));Q.append(dot.outputs['Value'])
  qx,qy,qz=Q;safe=sc(n,l,'MAXIMUM',qz,1.)
  u=sc(n,l,'ADD',sc(n,l,'MULTIPLY',sc(n,l,'DIVIDE',qx,safe),float(K[0,0]/W)),float(K[0,2]/W));v=sc(n,l,'SUBTRACT',float(1-K[1,2]/H),sc(n,l,'MULTIPLY',sc(n,l,'DIVIDE',qy,safe),float(K[1,1]/H)))
  uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs['X']);l.new(v,uv.inputs['Y'])
  a=image_node(n,l,mask,uv.outputs[0]);z=image_node(n,l,depth,uv.outputs[0]);A=n.new('ShaderNodeSeparateColor');l.new(a.outputs['Color'],A.inputs[0]);B=n.new('ShaderNodeSeparateColor');l.new(z.outputs['Color'],B.inputs[0]);obs=A.outputs[0];dep=sc(n,l,'MULTIPLY',B.outputs[0],65535*.05)
  diff=sc(n,l,'ABSOLUTE',sc(n,l,'SUBTRACT',dep,qz));sim=sc(n,l,'LESS_THAN',diff,sc(n,l,'MAXIMUM',65.,sc(n,l,'MULTIPLY',dep,.045)))
  gate=sc(n,l,'MULTIPLY',obs,sc(n,l,'MULTIPLY',sim,sc(n,l,'GREATER_THAN',qz,300.)));flag=n.new('ShaderNodeValue');flag.name='801 day proxy cut enabled';flag.outputs[0].default_value=0.;flags.append(flag)
  # No transparent cut: attach bounded licensed photographic radiance to
  # actual existing world depth. A soft alpha edge preserves the old material.
  photo=n.new('ShaderNodeTexImage');photo.image=im;photo.extension='CLIP';l.new(uv.outputs[0],photo.inputs[0]);radiance=n.new('ShaderNodeEmission');l.new(photo.outputs['Color'],radiance.inputs[0]);radiance.inputs['Strength'].default_value=1.
  mix=n.new('ShaderNodeMixShader');l.new(sc(n,l,'MULTIPLY',flag.outputs[0],sc(n,l,'MULTIPLY',gate,photo.outputs['Alpha'])),mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(radiance.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 print('801 actual mesh faces',len(mesh.polygons),'affected day materials',len(flags),flush=True)
 return o,flags
def toggle_day_proxy_804(state,enabled):
 o,flags=state;o.hide_render=True # original geometry always retained; proxy source not drawn
 for q in flags:q.outputs[0].default_value=float(enabled)
