"""Dusk-only experimental static photogrammetric skyline.
The native photo alpha masks overlapping old physical geometry from the
source's fixed world projection, not from current viewer position. Existing
context outside observed photo silhouette remains. Compare split and
inferred continuous depth versions independently before selection."""
import bpy,numpy as np,json,math
from pathlib import Path
P=Path.cwd()/'quality-pilot-387/skyline-sweep-505';rep=json.load(open(P/'report-private.json'));C=rep['sourceCameraWorldM'];W,H=rep['nativeTextureSize'];f=W/(2*math.tan(math.radians(95)/2));cy=H*.77
im=bpy.data.images.load(str(P/'native-color-alpha.png'),check_existing=True);im.colorspace_settings.name='sRGB';im.pack()
mat=bpy.data.materials.new('505 fixed native dusk source radiance');mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');tr=n.new('ShaderNodeBsdfTransparent');em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;tex=n.new('ShaderNodeTexImage');tex.image=im;tex.extension='CLIP';uv=n.new('ShaderNodeUVMap');uv.uv_map='PhotoUV';l.new(uv.outputs[0],tex.inputs[0]);l.new(tex.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(tex.outputs['Alpha'],mix.inputs[0]);l.new(tr.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs[0])
surfaces={}
for mode,fn in [('split','mesh-private.npz'),('continuous','mesh-continuous-private.npz')]:
 q=np.load(P/fn);a=q['positions'];positions=np.stack([a[:,0],-a[:,2],a[:,1]],axis=-1);mesh=bpy.data.meshes.new('505 '+mode+' measured skyline');mesh.from_pydata(positions.tolist(),[],q['triangles'].tolist());mesh.update();o=bpy.data.objects.new('505 fixed skyline '+mode,mesh);bpy.context.collection.objects.link(o);o.data.materials.append(mat);u=o.data.uv_layers.new(name='PhotoUV')
 li=np.empty(len(mesh.loops),dtype='i4');mesh.loops.foreach_get('vertex_index',li);u.data.foreach_set('uv',q['uv'][li].ravel());print('created skyline',mode,len(mesh.vertices),flush=True)
 o.hide_render=True;surfaces[mode]=o
# Fixed source-angle cutout of previous dusk city materials. Keep unobserved
# sky/occlusion context as existing geometry; no camera-dependent shader.
def scalar(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
cut=[]
for ma in bpy.data.materials:
 if not ma.name.startswith('407 east dusk ') or not ma.use_nodes:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket
 pos=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(C[0],-C[2],C[1]);l.new(pos.outputs['Position'],sub.inputs[0]);sep=n.new('ShaderNodeSeparateXYZ');l.new(sub.outputs[0],sep.inputs[0])
 X,Y,Z=sep.outputs;u=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',Y,X),-f/W),.5);v=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',Z,X),f/H),1-cy/H);uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1]);t=n.new('ShaderNodeTexImage');t.image=im;t.extension='CLIP';l.new(uv.outputs[0],t.inputs[0]);gate=scalar(n,l,'MULTIPLY',t.outputs['Alpha'],scalar(n,l,'GREATER_THAN',X,280.));flag=n.new('ShaderNodeValue');flag.name='505 fixed photo overlap enable';flag.outputs[0].default_value=0.;cut.append(flag)
 k=scalar(n,l,'MULTIPLY',gate,flag.outputs[0]);tr=n.new('ShaderNodeBsdfTransparent');m=n.new('ShaderNodeMixShader');l.new(k,m.inputs[0]);l.new(old,m.inputs[1]);l.new(tr.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface'])
def skyline_sweep_mode_506(mode):
 for flag in cut:flag.outputs[0].default_value=0. if mode=='base' else 1.
 for k,o in surfaces.items():o.hide_render=k!=mode
print('505 static skyline alternatives',[(k,len(o.data.vertices),len(o.data.polygons)) for k,o in surfaces.items()],'overlap materials',len(cut),flush=True)
