"""North river-bank physical nighttime candidate. Full-cell window lights from
1161; an arched hotel crown fitted to training silhouette in 1049. No per-pixel
dusk emission, no billboard, no exact night occupancy assertion. Reversible."""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016';d=p/'joint-bank-1091/whole-window-1161'
r=json.load(open(d/'report-1161-private.json'));groups={}
for q in r['faces']:groups.setdefault(q['object'],[]).append(q)
rows=[]
G=json.load(open(p/'joint-bank-1091/geometry-1091-private.json'));G0=json.load(open(p/'actual-north-context-1029-private.json'))
for name,faces in groups.items():
 o=bpy.data.objects[name];o.data=o.data.copy();me=o.data;orig=[poly.material_index for poly in me.polygons];new=orig.copy();uv=me.uv_layers.new(name='1162 full window metric UV')
 for q in faces:
  fi=q['face'];poly=me.polygons[fi];assert set(int(i) for i in poly.vertices)==set(q['vertexIndices'])
  old=me.materials[orig[fi]];mat=old.copy();mat.name=f"1162 full windows {q['objectId']}:{fi}";n=mat.node_tree.nodes;l=mat.node_tree.links;bs=next((a for a in n if a.type=='BSDF_PRINCIPLED'),None)
  if bs is None:continue
  VV=np.asarray(G.get(str(q['objectId']),G0[q['objectId']])['V']);P=np.asarray(q['cornersWorld']);uvs=[(0,0),(1,0),(1,1),(0,1)]
  for li in poly.loop_indices:
   vi=me.loops[li].vertex_index;j=int(np.argmin(np.linalg.norm(P-VV[vi],axis=1)));uv.data[li].uv=uvs[j]
  tex=n.new('ShaderNodeTexImage');tex.name='1162 inferred whole-window occupancy';tex.image=bpy.data.images.load(str(d/q['texture']),check_existing=True);tex.extension='CLIP';tex.interpolation='Closest';t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;l.new(t.outputs[0],tex.inputs[0])
  em=bs.inputs['Emission Strength'];a=n.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=1.7;l.new(tex.outputs['Alpha'],a.inputs[0]);m=n.new('ShaderNodeMath');m.operation='MAXIMUM';l.new(a.outputs[0],m.inputs[1]);oldem=em.links[0].from_socket if em.is_linked else None
  if oldem:l.new(oldem,m.inputs[0])
  else:m.inputs[0].default_value=em.default_value
  l.new(m.outputs[0],em);ec=bs.inputs['Emission Color'];mix=n.new('ShaderNodeMixRGB');l.new(tex.outputs['Alpha'],mix.inputs[0]);oldc=ec.links[0].from_socket if ec.is_linked else None
  if oldc:l.new(oldc,mix.inputs[1])
  else:mix.inputs[1].default_value=ec.default_value
  l.new(tex.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],ec);new[fi]=len(me.materials);me.materials.append(mat)
 rows.append((o,orig,new))
# 1049 fitted closed crown; front and side have physically consistent bays.
A=json.load(open(p/'parametric-arch-1049-public.json'))['parameters'];w,h,dep=A['width'],A['archHeight'],A['depth'];C0=np.array([A['centerX'],A['baseY'],A['centerZ']]);yaw=np.deg2rad(A['yawDegrees']);a=np.array([np.cos(yaw),0,np.sin(yaw)]);b=np.array([-np.sin(yaw),0,np.cos(yaw)]);up=np.array([0,1,0])
theta=np.linspace(-np.pi/2,np.pi/2,41);U=w/2*np.sin(theta);Y=h*np.cos(theta)**A['archProfileExponent'];V=C0+U[:,None]*a+Y[:,None]*up;V=np.concatenate([V-dep/2*b,V+dep/2*b]);N=len(theta);F=[tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]
for i in range(N-1):F.append((i,i+1,N+i+1,N+i))
F.append((0,N,2*N-1,N-1));me=bpy.data.meshes.new('1162 fitted solid northern crown');me.from_pydata((V[:,[0,2,1]]*[1,-1,1]).tolist(),[],F);me.update();crown=bpy.data.objects.new('1162 arched northern hotel crown',me);bpy.context.collection.objects.link(crown)
# Whole architectural bands and inset window bays, based on broad horizontal
# dusk source bands; not reproducing the blurred color image.
m=bpy.data.materials.new('1162 rose glass warm crown');m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.35;bs.inputs['Metallic'].default_value=.2
def op(k,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=k
 for k,v in enumerate((a,b)):
  if isinstance(v,(float,int,np.floating)):q.inputs[k].default_value=float(v)
  else:l.new(v,q.inputs[k])
 return q.outputs[0]
def mul(a,b):return op('MULTIPLY',a,b)
def mix(f,a,b):
 q=n.new('ShaderNodeMixRGB');l.new(f,q.inputs[0])
 for i,v in enumerate((a,b),1):
  if isinstance(v,tuple):q.inputs[i].default_value=(*v,1)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
t=n.new('ShaderNodeUVMap');t.uv_map='1162 crown facade metric';sp=n.new('ShaderNodeSeparateXYZ');l.new(t.outputs[0],sp.inputs[0])
X=sp.outputs['X'];Y=sp.outputs['Y'];row=op('DIVIDE',Y,3.15);col=op('DIVIDE',X,3.3);r0=op('FRACT',row);c0=op('FRACT',col)
win=mul(mul(op('GREATER_THAN',r0,.14),op('LESS_THAN',r0,.77)),mul(op('GREATER_THAN',c0,.11),op('LESS_THAN',c0,.89)))
band=op('GREATER_THAN',r0,.83)
base=mix(band,(.065,.051,.044),(.23,.17,.11));l.new(base,bs.inputs['Base Color'])
# Stable coherent variation in complete cells; actual broad bright bands in
# dusk source support a representative warm illuminated dome.
cell=n.new('ShaderNodeCombineXYZ');l.new(op('FLOOR',row),cell.inputs['X']);l.new(op('FLOOR',col),cell.inputs['Y']);cell.inputs['Z'].default_value=82
rand=n.new('ShaderNodeTexWhiteNoise');rand.noise_dimensions='3D';l.new(cell.outputs[0],rand.inputs['Vector'])
lit=mul(win,op('LESS_THAN',rand.outputs['Value'],.53));strength=op('ADD',mul(lit,1.1),mul(band,.11));gate=n.new('ShaderNodeValue');gate.outputs[0].default_value=0.;l.new(mul(strength,gate.outputs[0]),bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(.95,.66,.35,1)
me.materials.append(m);uv=me.uv_layers.new(name='1162 crown facade metric')
for poly in me.polygons:
 for li in poly.loop_indices:
  vi=me.loops[li].vertex_index;k=vi%N
  if poly.index in (0,1):uv.data[li].uv=(float(U[k]+w/2),float(V[vi,1]-A['baseY']))
  else:uv.data[li].uv=(float(dep if vi>=N else 0),float(V[vi,1]-A['baseY']))
o=bpy.data.objects['solid north context 293504473'];o.data=o.data.copy();old=np.asarray([v.co[:] for v in o.data.vertices],dtype='f4');change=old.copy();Mw=o.matrix_world.copy();inv=Mw.inverted();clamp=0
for i,v in enumerate(o.data.vertices):
 W=Mw@v.co
 if W.z>A['baseY']+.03:W.z=A['baseY']-.035;change[i]=inv@W;clamp+=1
assert clamp>0,clamp
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);enabled=mode=='night'
 for ob,orig,new in rows:ob.data.polygons.foreach_set('material_index',new if enabled else orig);ob.data.update()
 o.data.vertices.foreach_set('co',(change if enabled else old).ravel());o.data.update();crown.hide_render=not enabled;crown.hide_viewport=not enabled;gate.outputs[0].default_value=1.0 if enabled else 0
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1162-public.json').write_text(json.dumps({'objects':len(rows),'windowFaces':sum(sum(x!=y for x,y in zip(a,b)) for _,a,b in rows),'clampedRoofVertices':clamp,'closedCrownFaces':len(F),'mode':'night-only experimental','limits':'Geometry 1049 calibrated dusk outline, source-inspired coherent physical glass and broad window bands. Whole-room light patterns inferred from 1161 dusk sources; not exact night occupancy. Original daytime/dusk geometry preserved. Actual render tests required.'},indent=2));print('1162 physical north context',len(rows),clamp,len(F),flush=True)
