"""Static three-anchor dusk skyline. Masks use fixed source projections only; all source images are training data."""
import bpy,numpy as np,json,math
from pathlib import Path
def scalar(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]

P=Path.cwd()/'quality-pilot-387/skyline-multi-static-516'
surfaces={};sources=[]
for anchor in ('center','south','north'):
 rep=json.load(open(P.parent/('skyline-consensus-'+anchor+'-515')/'report-private.json'))
 C=rep['sourceCameraWorldM'];W,H=rep['nativeTextureSize'];f=W/(2*math.tan(math.radians(95)/2));cy=H*.77
 im=bpy.data.images.load(str(P/(anchor+'-color-alpha.png')),check_existing=True);im.colorspace_settings.name='sRGB';im.pack()
 sources.append((C,W,H,f,cy,im))
 mat=bpy.data.materials.new('516 fixed native dusk '+anchor);mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');tr=n.new('ShaderNodeBsdfTransparent');em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;tex=n.new('ShaderNodeTexImage');tex.image=im;tex.extension='CLIP';uv=n.new('ShaderNodeUVMap');uv.uv_map='PhotoUV';l.new(uv.outputs[0],tex.inputs[0]);l.new(tex.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(tex.outputs['Alpha'],mix.inputs[0]);l.new(tr.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs[0])
 q=np.load(P/(anchor+'-mesh-private.npz'));a=q['positions'];positions=np.stack([a[:,0],-a[:,2],a[:,1]],axis=-1);mesh=bpy.data.meshes.new('516 '+anchor+' measured skyline');mesh.from_pydata(positions.tolist(),[],q['triangles'].tolist());mesh.update();o=bpy.data.objects.new('516 fixed skyline '+anchor,mesh);bpy.context.collection.objects.link(o);o.data.materials.append(mat);u=o.data.uv_layers.new(name='PhotoUV')
 li=np.empty(len(mesh.loops),dtype='i4');mesh.loops.foreach_get('vertex_index',li);u.data.foreach_set('uv',q['uv'][li].ravel());print('created skyline',anchor,len(mesh.vertices),flush=True)
 o.hide_render=True;surfaces[anchor]=o

cut=[]
for ma in bpy.data.materials:
 if not ma.name.startswith('407 east dusk ') or not ma.use_nodes:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket
 combined=0.
 for C,W,H,f,cy,im in sources:
  pos=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(C[0],-C[2],C[1]);l.new(pos.outputs['Position'],sub.inputs[0]);sep=n.new('ShaderNodeSeparateXYZ');l.new(sub.outputs[0],sep.inputs[0])
  X,Y,Z=sep.outputs;u=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',Y,X),-f/W),.5);v=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',Z,X),f/H),1-cy/H);uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1]);t=n.new('ShaderNodeTexImage');t.image=im;t.extension='CLIP';l.new(uv.outputs[0],t.inputs[0]);gate=scalar(n,l,'MULTIPLY',t.outputs['Alpha'],scalar(n,l,'GREATER_THAN',X,280.))
  combined=scalar(n,l,'MAXIMUM',combined,gate)
 flag=n.new('ShaderNodeValue');flag.name='516 static overlap enable';flag.outputs[0].default_value=0.;cut.append(flag)
 k=scalar(n,l,'MULTIPLY',combined,flag.outputs[0]);tr=n.new('ShaderNodeBsdfTransparent');m=n.new('ShaderNodeMixShader');l.new(k,m.inputs[0]);l.new(old,m.inputs[1]);l.new(tr.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface'])
def skyline_sweep_mode_506(mode):
 for flag in cut:flag.outputs[0].default_value=float(mode=='multi')
 for o in surfaces.values():o.hide_render=mode!='multi'
print('516 static meshes',[(k,len(o.data.polygons)) for k,o in surfaces.items()],'overlap materials',len(cut),flush=True)
