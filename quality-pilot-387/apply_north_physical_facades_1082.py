"""Alternative: remove baked northern dusk projector and use bespoke
physical facade materials controlled by 1076/1081 source palettes and
where qualified repetitive pitches. This is explicit authored geometry+
material, not a claim of exact measured windows. Keep original on non-dusk
for isolated A/B; materials are day/night-capable after validation."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/geometry-audit-1061/clean-facades-1076/style-1081';data=json.load(open(p/'style-1081-public.json'));controls=[]
for m in bpy.data.materials:
 if m.use_nodes:
  q=m.node_tree.nodes.get('Northern observed dusk toggle 463')
  if q:controls.append(q)
assert controls
objects=[]
def linear(c):return np.where(np.asarray(c)<=.04045,np.asarray(c)/12.92,((np.asarray(c)+.055)/1.055)**2.4)
for st in data['styles']:
 o=bpy.data.objects.get(st['object']);assert o and o.type=='MESH',st['object'];old=o.data;o.data=old.copy();me=o.data;original=[poly.material_index for poly in me.polygons];uv=me.uv_layers.new(name='1082 face metric UV');ma=bpy.data.materials.new('1082 source paletted physical facade '+str(st['objectId']));ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Metallic'].default_value=.25
 def node(op,a=None,b=None):
  q=n.new('ShaderNodeMath');q.operation=op
  for i,x in enumerate([a,b]):
   if x is None:continue
   if isinstance(x,(int,float)):q.inputs[i].default_value=x
   else:l.new(x,q.inputs[i])
  return q.outputs[0]
 def mix(a,b,f):
  q=n.new('ShaderNodeMixRGB');l.new(f,q.inputs[0]);
  for i,x in enumerate((a,b),1):
   if isinstance(x,(tuple,list,np.ndarray)):q.inputs[i].default_value=tuple(x) if len(x)==4 else (*x,1)
   else:l.new(x,q.inputs[i])
  return q.outputs[0]
 uvnode=n.new('ShaderNodeUVMap');uvnode.uv_map=uv.name;sep=n.new('ShaderNodeSeparateXYZ');l.new(uvnode.outputs[0],sep.inputs[0]);x=node('DIVIDE',sep.outputs['X'],st['horizontal']['pitchM']);y=node('DIVIDE',sep.outputs['Y'],st['vertical']['pitchM']);fx=node('FRACT',x);fy=node('FRACT',y)
 # Some towers show curtain wall with fine mullions, others more masonry.
 glass_ratio=.8 if st['objectId'] in (78,80,84,90,92,97,110,235) else .68;minu=(1-glass_ratio)/2;minv=.14 if glass_ratio>.7 else .22
 wx=node('MULTIPLY',node('GREATER_THAN',fx,minu),node('LESS_THAN',fx,1-minu));wy=node('MULTIPLY',node('GREATER_THAN',fy,minv),node('LESS_THAN',fy,.89));window=node('MULTIPLY',wx,wy)
 # Actual pillar vs glazing palette is uncertain. Use source chromaticity and
 # plausible diffuse reflectance, not direct bright dusk baked radiance.
 mid=linear(st['midtoneRGB']);dark=linear(st['darkRGB']);bright=linear(st['brightRGB']);frame=np.clip(mid*.80+.045,.075,.46);glass=np.clip(dark*.55+.014,.025,.24);light=np.clip(bright*.52+.035,.12,.62)
 cell=n.new('ShaderNodeCombineXYZ');l.new(node('FLOOR',x),cell.inputs['X']);l.new(node('FLOOR',y),cell.inputs['Y']);cell.inputs['Z'].default_value=float(st['objectId']%101)*.31;rand=n.new('ShaderNodeTexWhiteNoise');rand.noise_dimensions='3D';l.new(cell.outputs[0],rand.inputs['Vector']);variation=node('MULTIPLY_ADD',rand.outputs['Value'],.28);variation.node.inputs[2].default_value=.85
 glassVar=mix(glass,np.clip(glass*1.5+.025,0,1),rand.outputs['Value']);col=mix(frame,glassVar,window);l.new(col,bs.inputs['Base Color']);rough=node('MULTIPLY_ADD',window,-.32);rough.node.inputs[2].default_value=.68;l.new(rough,bs.inputs['Roughness'])
 bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.28;bump.inputs['Distance'].default_value=.10;l.new(node('SUBTRACT',1.,window),bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
 # Per-cell stable light occupancy. Higher emission only on windows, never
 # foreground lamp color pasted onto building. Source occupancy not count.
 probability=float(np.clip(st['relativeBrightFraction']/.60,.015,.55));lit=node('MULTIPLY',window,node('LESS_THAN',rand.outputs['Value'],probability));em=n.new('ShaderNodeValue');em.name='1082 mode window emission';em.outputs[0].default_value=1.;l.new(node('MULTIPLY',lit,em.outputs[0]),bs.inputs['Emission Strength']);l.new(mix(np.clip(light*.73,0,1),np.clip([light[0]*1.10,light[1]*.93,light[2]*.65],0,1),rand.outputs['Value']),bs.inputs['Emission Color'])
 mi=len(me.materials);me.materials.append(ma);new=original.copy();faces=0
 for poly in me.polygons:
  vv=np.array([(o.matrix_world@me.vertices[me.loops[j].vertex_index].co)[:] for j in poly.loop_indices]);height=np.ptp(vv[:,2]);
  if len(vv)<3 or height<3:continue
  # metric U on horizontal edge, V absolute elevation; separate faces and
  # keep floor elevations consistent around the entire building.
  pair=max(((np.linalg.norm(a[:2]-b[:2]),a,b) for a in vv for b in vv),key=lambda t:t[0]);W,A,B=pair
  if W<.5:continue
  T=(B[:2]-A[:2])/W
  for j,v in zip(poly.loop_indices,vv):uv.data[j].uv=(float(np.dot(v[:2]-A[:2],T)),float(v[2]))
  new[poly.index]=mi;faces+=1
 objects.append((o,original,new,em,faces))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);enabled=mode=='dusk'
 if enabled:
  for q in controls:q.outputs[0].default_value=0.
 for o,old,new,em,faces in objects:
  o.data.polygons.foreach_set('material_index',new if enabled else old);o.data.update();em.outputs[0].default_value={'day':0.,'dusk':1.3,'night':3.0}.get(mode,0.)
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1082-public.json').write_text(json.dumps({'buildings':len(objects),'verticalFaces':sum(x[-1] for x in objects),'projectorDisabledControls':len(controls),'sourceHorizontalCandidates':data['sourceHorizontalCandidates'],'sourceVerticalCandidates':data['sourceVerticalCandidates'],'mode':'dusk isolated experiment','limits':'Procedural facade appearance with limited native source style candidates, most exact window dimensions unavailable. Actual A/B required.'},indent=2));print('1082 physical facade buildings',len(objects),flush=True)
# Export exact original 463 source projection node constants to infer true
# source semantic masks. This is read-only and does not change the A/B.
exec(compile((Path.cwd()/'quality-pilot-387/export_projector_camera_1092.py').read_text(),'indexed_projector_export','exec'),{'__name__':'__main__'})
