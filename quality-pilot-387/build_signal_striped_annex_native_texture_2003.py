"""Map source-consensus wall texture to actual source-aligned physical mesh
faces only. Preserve shadable relief and existing base material wherever
the independent training atlas is transparent; no billboard or emissive
source photograph. Mode's existing physical lighting remains."""
import bpy,numpy as np,sys,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-striped-annex-native-atlas-plane-private.npz');center,U,N=Q['centerXZ'],Q['uDirection'],Q['normal'];u0,u1,y0,y1=[float(Q[k])for k in ('u0','u1','y0','y1')];o=bpy.data.objects['1651 Signal Tower source-constrained'];m=o.data;W=np.array([list(o.matrix_world@v.co)for v in m.vertices]);P=W[:,[0,2,1]];P[:,2]*=-1;u=(P[:,[0,2]]-center)@U;d=(P[:,[0,2]]-center)@N;y=P[:,1];mode=sys.argv[-1]
uv=m.uv_layers.new(name='2003 source-aligned annex wall UV');forloop=np.array([[(u[i]-u0)/(u1-u0),(y[i]-y0)/(y1-y0)]for i in range(len(P))],np.float32);li=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',li);uv.data.foreach_set('uv',forloop[li].ravel())
im=bpy.data.images.load(str(R/'northern-striped-annex-wall-clean-atlas-private.png'),check_existing=False);im.pack();normalT=o.matrix_world.to_3x3().inverted().transposed();selected=[];mapping={};counts={}
for p in m.polygons:
 vs=np.array(p.vertices);uc=float(np.mean(u[vs]));yc=float(np.mean(y[vs]));dc=float(np.median(d[vs]));wn=normalT@p.normal;wn.normalize();dot=float(np.array([wn.x,-wn.y])@N);mi=p.material_index;old=m.materials[mi]
 if not old or not (u0-.12<uc<u1+.12 and y0-.12<yc<y1+.12 and -.55<dc<.50 and abs(dot)>.75):continue
 name=old.name
 if not any(k in name for k in ('cream painted concrete','red-brown ceramic brick band','light cream moulded','dark brown timber frame','dark reflective glazing')):continue
 if mi not in mapping:
  q=old.copy();q.name=f'2003 native annex front {mode} {old.name[:40]}';q.use_nodes=True;nt=q.node_tree;bs=next((n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'),None)
  if not bs:continue
  tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im;tex.extension='CLIP';tex.interpolation='Linear';uvmap=nt.nodes.new('ShaderNodeUVMap');uvmap.uv_map=uv.name;nt.links.new(uvmap.outputs['UV'],tex.inputs['Vector']);factor=nt.nodes.new('ShaderNodeMath');factor.operation='MULTIPLY';factor.inputs[1].default_value=.85 if mode=='dusk' else .48 if mode=='day' else .48;nt.links.new(tex.outputs['Alpha'],factor.inputs[0]);mix=nt.nodes.new('ShaderNodeMixRGB');mix.blend_type='MIX';nt.links.new(factor.outputs[0],mix.inputs[0]);oldinp=bs.inputs['Base Color']
  if oldinp.is_linked:nt.links.new(oldinp.links[0].from_socket,mix.inputs[1])
  else:mix.inputs[1].default_value=oldinp.default_value
  nt.links.new(tex.outputs['Color'],mix.inputs[2]);nt.links.new(mix.outputs[0],bs.inputs['Base Color']);m.materials.append(q);mapping[mi]=len(m.materials)-1
 p.material_index=mapping[mi];selected.append(p.index);counts[name]=counts.get(name,0)+1
assert len(selected)>100,len(selected)
rep={'limits':'Native three-photo source agreement with geometric UVs on actual front-facing source-aligned mesh; retains mode physical lighting and underlying PBR at transparent/uncertain texels. Inferred capture color, not measured albedo.','mode':mode,'texturedFaces':len(selected),'updatedMaterials':counts,'blendStrength':.85 if mode=='dusk' else .48}
(R/f'northern-striped-annex-native-texture-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-striped-annex-native-2003-trial.blend'),compress=False)
