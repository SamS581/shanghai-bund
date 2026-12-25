"""Reversible night-only candidate on existing 617 measured tower and
retained lantern: 949 high-detail fixed wall UVs, gated 950 lantern source
projection and local cornice uplights. Geometry unchanged. Historic light
pattern and actual 2025 color prior not treated as exact modern photometry."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'customs-tower-night-949';R=json.load(open(d/'atlas-949-public.json'));Q=json.load(open(d/'lantern-950-private.json'));rows=[]
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
def scalar(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def vec(n,l,op,a,b=None):
 q=n.new('ShaderNodeVectorMath');q.operation=op;l.new(a,q.inputs[0])
 if b is not None:
  if isinstance(b,Vector):q.inputs[1].default_value=b
  else:l.new(b,q.inputs[1])
 return q.outputs['Value'] if op=='DOT_PRODUCT' else q.outputs[0]
def blend(n,l,prior,tx,w):
 em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);m=n.new('ShaderNodeMixShader');l.new(w,m.inputs[0]);l.new(prior,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);return m.outputs[0]
for ma in bpy.data.materials:
 if not ma.use_nodes:continue
 parts=ma.name.split();face='-'.join(parts[1:3]) if ma.name.startswith('617 ') and len(parts)>3 else None
 high=face in R['faces'];lantern=ma.name.startswith('660 inferred lantern warm wash')
 if not (high or lantern):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket;sw=n.new('ShaderNodeValue');sw.name='950 physical tower night detail';sw.outputs[0].default_value=0.
 if high:
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(d/(face+'-949-rgba.png')),check_existing=True);tx.extension='CLIP';w=scalar(n,l,'MULTIPLY',tx.outputs['Alpha'],scalar(n,l,'MULTIPLY',sw.outputs[0],.86));prev=blend(n,l,prev,tx,w)
 else:
  geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);height=scalar(n,l,'GREATER_THAN',sep.outputs['Z'],58.1)
  for q in Q:
   C=B(q['C']);A=np.array(q['R']);delta=vec(n,l,'SUBTRACT',geo.outputs['Position'],C);X=vec(n,l,'DOT_PRODUCT',delta,B(A[0]));Y=vec(n,l,'DOT_PRODUCT',delta,B(A[1]));Z=vec(n,l,'DOT_PRODUCT',delta,B(A[2]));den=scalar(n,l,'MAXIMUM',Z,.01);uv=n.new('ShaderNodeCombineXYZ');f=q['focalPx']
   l.new(scalar(n,l,'ADD',.5,scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',X,den),f/1500)),uv.inputs[0]);l.new(scalar(n,l,'SUBTRACT',.5,scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',Y,den),f/1000)),uv.inputs[1]);tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(d/q['file']),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0]);g=scalar(n,l,'GREATER_THAN',scalar(n,l,'MULTIPLY',vec(n,l,'DOT_PRODUCT',geo.outputs['True Normal'],vec(n,l,'NORMALIZE',delta)),-1),.17);w=scalar(n,l,'MULTIPLY',scalar(n,l,'MULTIPLY',tx.outputs['Alpha'],g),scalar(n,l,'MULTIPLY',height,scalar(n,l,'MULTIPLY',sw.outputs[0],.74)));prev=blend(n,l,prev,tx,w)
 l.new(prev,out.inputs['Surface']);rows.append({'material':ma.name,'face':face if high else 'lantern'})
assert len(rows)>=6,rows
# Conservatively illuminate actual stone relief/cornice via localized
# physical spot sources. The archival photos show repeated sill uplights,
# but exact fixture wattage/dimensions/location are not surveyed.
fits=[json.load(open(p/'customs-south-clock-592/lower-shaft-fit-612-private.json')),json.load(open(p/'customs-south-clock-592/tower-shell-fit-611-private.json'))['fit']]
lights=[]
for i,f in enumerate(fits):
 a=math.radians(f['orientationEastDeg']);E=np.array([math.cos(a),0,math.sin(a)]);N=np.array([math.sin(a),0,-math.cos(a)]);C=np.array([f['centerXZ'][0],0,f['centerXZ'][1]]);he,hn=f['halfWidthsM'];bot=f['bottomHeightM']
 for k,n,t,depth,hw in [('east',E,-N,he,hn),('north',N,E,hn,he),('south',-N,-E,hn,he)]:
  for j,s in enumerate([-.63,0.,.63]):
   P=C+n*(depth+.58)+t*(s*hw)+[0,bot+.03,0];target=C+n*(depth-.10)+t*(s*hw)+[0,bot+3.8,0]
   light=bpy.data.lights.new(f'950 {i} {k} sill uplight {j}',type='SPOT');light.energy=0.;light.color=(1.,.74,.44);light.spot_size=math.radians(56);light.spot_blend=.80;light.shadow_soft_size=.22
   if hasattr(light,'use_custom_distance'):light.use_custom_distance=True;light.cutoff_distance=13.
   ob=bpy.data.objects.new(light.name,light);bpy.context.collection.objects.link(ob);ob.location=B(P);ob.rotation_euler=(B(target)-ob.location).to_track_quat('-Z','Y').to_euler();ob['950 night watts']=95. if i else 75.;lights.append({'object':ob.name,'worldM':P.tolist(),'inferredW':ob['950 night watts']})
(d/'scene-950-public.json').write_text(json.dumps({'materials':rows,'localizedSpotlights':lights,'limits':'High-resolution archive training detail with modern color prior; physical spot positions based approximate ledge geometry, inferred powers. No exact photometric measurement, no change to day/dusk. Actual comparisons required.'},indent=2));print('950',len(rows),len(lights),flush=True)
