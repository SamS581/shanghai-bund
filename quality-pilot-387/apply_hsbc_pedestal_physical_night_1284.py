"""Remove wrong photographic roof-pedestal fragments on the actual mapped
HSBC front quad. Use the previously verified CC0 fixed local daylight
reflectance estimate and physical stone shading, with bounded warm light
fallback. Night only; preserve exact dusk/day material and all geometry."""
import bpy,json,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-pedestal-1283';r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));ref=json.load(open(p/'modern-west-night-1187/hsbc-warm-1192-public.json'));col=np.array(ref['regions']['dome']['normalizedLinearColor']);C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);N=Vector((np.sin(ang),np.cos(ang),0));O=Vector((C[0],-C[1],0))
ob=bpy.data.objects.get('landmark 178407325 part 5');assert ob and ob.type=='MESH';ob.data=ob.data.copy();me=ob.data;M=ob.matrix_world;v=[M@q.co for q in me.vertices];ns=np.array([(q-O).dot(N) for q in v]);ys=np.array([q.z for q in v]);lo,hi=float(ns.min()),float(ns.max());y0,y1=float(ys.min()),float(ys.max());assert hi-lo>5 and 20<y0<40 and 2<y1-y0<12,(lo,hi,y0,y1)
uv=me.uv_layers.new(name='1284 fixed pedestal physical UV')
for f in me.polygons:
 for li in f.loop_indices:
  i=me.loops[li].vertex_index;uv.data[li].uv=((hi-ns[i])/(hi-lo),(ys[i]-y0)/(y1-y0))
gates=[]
for i,ma0 in enumerate(list(me.materials)):
 if not ma0 or not ma0.use_nodes:continue
 ma=ma0.copy();ma.name='1284 lower pedestal physical '+ma0.name;n=ma.node_tree.nodes;l=ma.node_tree.links;o=next(x for x in n if x.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket;bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Roughness'].default_value=.77;bs.inputs['Metallic'].default_value=0.
 T=n.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(d/'pedestal-estimated-diffuse.png'),check_existing=True);T.extension='CLIP';u=n.new('ShaderNodeUVMap');u.uv_map=uv.name;l.new(u.outputs['UV'],T.inputs[0]);l.new(T.outputs['Color'],bs.inputs['Base Color'])
 warm=n.new('ShaderNodeMixRGB');warm.blend_type='MULTIPLY';warm.inputs[0].default_value=.78;warm.inputs[2].default_value=tuple(np.clip(col,.10,1.))+(1.,);l.new(T.outputs['Color'],warm.inputs[1]);l.new(warm.outputs[0],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=.24
 gate=n.new('ShaderNodeValue');gate.outputs[0].default_value=0.;gates.append(gate);mix=n.new('ShaderNodeMixShader');l.new(gate.outputs[0],mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(bs.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],o.inputs['Surface']);me.materials[i]=ma
assert gates
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for g in gates:g.outputs[0].default_value=float(m=='night' and os.getenv('BUND_HSBC_PEDESTAL','1')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1284-public.json').write_text(json.dumps({'object':ob.name,'boundsAlongHeightM':[lo,hi,y0,y1],'physicalMaterialCount':len(gates),'mode':'night only','limits':'Fixed observed facade albedo approximation + actual physical lights and bounded inferred warm emissive contribution. No changed geometry or current source night photo overlay.'},indent=2));print('1284 HSBC fixed physical pedestal',len(gates),flush=True)
