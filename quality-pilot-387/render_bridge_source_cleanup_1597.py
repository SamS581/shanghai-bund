"""Scoped new-east-view cleanup: old west-facing source depth and broad
land conflict with separately mapped east city. New candidate scene only.
No old Bund geometry edits; no claim generic materials are realistic."""
import bpy,numpy as np,math,json,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_dongchang_elevated_passage_1591.py').read_text();exec(compile(src.split('# Actual scene support')[0],'bridge1591','exec'));O=D/'actual-1597';O.mkdir(exist_ok=True)
hidden=[]
for name in ('fixed source-material far skyline depth mesh','mapped far east land actual bank'):
 ob0=bpy.data.objects.get(name)
 if ob0:ob0.hide_render=True;hidden.append(name)
# Physical replacement for legacy photograph-projected building materials,
# only mapped solid objects within 130m of this passage. Exact geometry
# unchanged; measured distant skyline from previous Bund view preserved.
def has_texture(ob):
 return any(m and m.use_nodes and any(n.type=='TEX_IMAGE' for n in m.node_tree.nodes)for m in ob.data.materials)
def near_box(ob):
 q=np.array([tuple(ob.matrix_world@Vector(v)) for v in ob.bound_box]);c=np.array([q[:,0].mean(),-q[:,1].mean()]);return np.linalg.norm(XZ-c,axis=1).min()<130
generic=[]
for ob0 in list(bpy.data.objects):
 if ob0.type!='MESH' or not ob0.name.startswith('solid east context ') or not near_box(ob0) or not has_texture(ob0):continue
 # Truly new physical diffuse glass/stone candidate, estimated grid rhythm.
 mat=basic('1597 mapped building known envelope fallback',(.27,.30,.31),.48,.08);N=mat.node_tree.nodes;L=mat.node_tree.links;B0=N.get('Principled BSDF');geo=N.new('ShaderNodeNewGeometry');sep=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Position'],sep.inputs[0]);no=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Normal'],no.inputs[0]);domin=mathnode(N,L,'GREATER_THAN',mathnode(N,L,'ABSOLUTE',no.outputs['X']),mathnode(N,L,'ABSOLUTE',no.outputs['Y']));mix=N.new('ShaderNodeMixRGB');L.new(domin,mix.inputs[0]);L.new(sep.outputs['X'],mix.inputs[1]);L.new(sep.outputs['Y'],mix.inputs[2]);u=mathnode(N,L,'FRACT',mathnode(N,L,'DIVIDE',mix.outputs[0],2.1));v=mathnode(N,L,'FRACT',mathnode(N,L,'DIVIDE',sep.outputs['Z'],3.5));gate=mathnode(N,L,'MULTIPLY',mathnode(N,L,'MULTIPLY',mathnode(N,L,'GREATER_THAN',u,.14),mathnode(N,L,'LESS_THAN',u,.86)),mathnode(N,L,'MULTIPLY',mathnode(N,L,'GREATER_THAN',v,.18),mathnode(N,L,'LESS_THAN',v,.84)));m=N.new('ShaderNodeMixRGB');L.new(gate,m.inputs[0]);m.inputs[1].default_value=(.39,.40,.39,1);m.inputs[2].default_value=(.11,.14,.16,1);L.new(m.outputs[0],B0.inputs['Base Color']);ob0.data=ob0.data.copy();ob0.data.materials.clear();ob0.data.materials.append(mat);generic.append(ob0.name)
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();checks=[]
for st in np.linspace(5,ST[-1]-5,17):
 c=world(path(st)+[0,1.65,0]);D0=Vector((0,0,-1));pos=c.copy();name='no-hit'
 for _ in range(25):
  hit,pt,nn,idx,obj,_=s.ray_cast(dg,pos,D0,distance=max(.03,2.2-(pos-c).length))
  if not hit:break
  if obj.hide_render:pos=pt+D0*.02;continue
  name=obj.name;break
 checks.append({'stationM':float(st),'visibleFloorFirstHit':name})
rep={'hiddenLegacyObjectsInCandidate':hidden,'physicallyOverriddenLegacyBuildingMaterials':generic,'sceneSupport':checks,'limits':'Alternately mapped geographic scene only; generic materials are explicitly estimated. No exact facade, real route or photorealism claim.'};(O/'audit-1597-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
rows=[];cases={'northbound-from-stairs-day':304.,'northbound-bridge-mid-day':255.};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases)
for key in keys:
 st=cases[key];C0=path(st)+[0,1.65,0];fw=path(max(0,st-13))-path(st);fw[1]-=.12;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.shift_x=cam.data.shift_y=0.;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'stationM':st,'actualRender':True,'seconds':time.time()-t});rep['renderRows']=rows;(O/'audit-1597-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
