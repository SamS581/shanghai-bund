"""Separate two Hyatt tower volumes from erroneously tall mapped podium.
Use the existing independently checked roof fit and 33-storey official
hotel architecture with source-informed glass/stone bays. Source side
orientation, exact detail and dynamic lighting inferred. Experimental
mode-gated scene candidate, no claim of recent night occupancy."""
import bpy,numpy as np,json,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';G=json.load(open(p/'north-context-1016/joint-bank-1091/geometry-1091-private.json'));r=json.load(open(p/'north-night-context-1158/hyatt-morphology-1169-public.json'));S=r['samples'];modes=set(os.getenv('BUND_HYATT_MODES','night,day,dusk').split(','))
cent={i:np.mean(np.array(G[str(i)]['V'])[:,[0,2]]*[1,-1],axis=0) for i in (98,99)};rows=[];strength=[]
def lin(c):
 a=np.array(c);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
stone=np.clip(lin(S['stone']['medianRGB'])*1.25,.03,.55);window=np.clip(lin(S['window']['darkRGB'])*.82,.015,.18);blue=np.clip(lin(S['blue_hour_glass']['darkRGB'])*.70,.018,.38)
def material(uvname,tower,side,pitch,bottom,top):
 m=bpy.data.materials.new(f'1170 Hyatt {tower} {side} physically shaded');m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['IOR'].default_value=1.48;b.inputs['Metallic'].default_value=.18 if side=='stone' else .38
 def op(k,a,c=0):
  q=n.new('ShaderNodeMath');q.operation=k
  for i,v in enumerate((a,c)):
   if isinstance(v,(int,float,np.floating)):q.inputs[i].default_value=float(v)
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 def mul(a,c):return op('MULTIPLY',a,c)
 def mix(a,c,f):
  q=n.new('ShaderNodeMixRGB');l.new(f,q.inputs[0])
  for i,v in enumerate((a,c),1):
   if isinstance(v,(list,tuple,np.ndarray)):q.inputs[i].default_value=(*v,1) if len(v)==3 else v
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 t=n.new('ShaderNodeUVMap');t.uv_map=uvname;sep=n.new('ShaderNodeSeparateXYZ');l.new(t.outputs[0],sep.inputs[0]);X=sep.outputs['X'];Y=sep.outputs['Y'];row=op('DIVIDE',op('SUBTRACT',Y,bottom),pitch);col=op('DIVIDE',X,3.75 if side=='glass' else 5.7);fr=op('FRACT',row);fc=op('FRACT',col)
 pane=mul(mul(op('GREATER_THAN',fr,.18),op('LESS_THAN',fr,.83)),mul(op('GREATER_THAN',fc,.10 if side=='glass' else .17),op('LESS_THAN',fc,.90 if side=='glass' else .62)))
 floor=op('LESS_THAN',fr,.13);mull=op('MAXIMUM',op('LESS_THAN',fc,.07),op('GREATER_THAN',fc,.94));frame=op('MAXIMUM',floor,mull)
 ci=n.new('ShaderNodeCombineXYZ');l.new(op('FLOOR',row),ci.inputs['X']);l.new(op('FLOOR',col),ci.inputs['Y']);ci.inputs['Z'].default_value=float(tower);rand=n.new('ShaderNodeTexWhiteNoise');rand.noise_dimensions='3D';l.new(ci.outputs[0],rand.inputs['Vector'])
 if side=='glass':
  c=mix(blue*.78,np.clip(blue*1.22,0,1),rand.outputs['Value']);base=mix(c,(.07,.076,.085),frame);rough=op('ADD',.20,mul(frame,.22))
 else:
  c=mix(window*.75,np.clip(window*1.2,0,1),rand.outputs['Value']);base=mix(stone,c,pane);rough=op('SUBTRACT',.66,mul(pane,.32))
 l.new(base,b.inputs['Base Color']);l.new(rough,b.inputs['Roughness']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.45;bump.inputs['Distance'].default_value=.09 if side=='glass' else .26;l.new(op('SUBTRACT',1.,pane),bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
 allowed=mul(op('GREATER_THAN',Y,17.6),op('LESS_THAN',Y,top-.8));lit=mul(mul(pane,allowed),op('LESS_THAN',rand.outputs['Value'],.19 if side=='glass' else .15));roof=mul(op('GREATER_THAN',Y,top-2.2),op('GREATER_THAN',fr,.60));power=op('ADD',mul(lit,.95),mul(roof,.25));v=n.new('ShaderNodeValue');v.outputs[0].default_value=0.;strength.append(v);l.new(mul(power,v.outputs[0]),b.inputs['Emission Strength']);b.inputs['Emission Color'].default_value=(.88,.61,.36,1)
 return m
for i in (80,98,99):
 q=G[str(i)];o=bpy.data.objects[q['object']];o.data=o.data.copy();me=o.data;old=np.array([v.co[:] for v in me.vertices],'f4');W=np.array(q['V']);assert len(W)==len(old);B=W[:,[0,2,1]]*[1,-1,1];new=np.array([o.matrix_world.inverted()@Vector(a) for a in B],dtype='f4');oldMat=[f.material_index for f in me.polygons];newMat=oldMat.copy();faces=0
 if i in (98,99):
  uv=me.uv_layers.new(name=f'1170 Hyatt {i} metric facade');bottom=float(B[:,2].min());top=float(B[:,2].max());pitch=(top-bottom)/33.;toward=cent[99 if i==98 else 98]-cent[i];toward/=np.linalg.norm(toward)
  mats={}
  for side in ('glass','stone'):mats[side]=len(me.materials);me.materials.append(material(uv.name,i,side,pitch,bottom,top))
  offset=0.
  for poly in me.polygons:
   vv=B[list(poly.vertices)]
   if np.ptp(vv[:,2])<30:continue
   pair=max(((np.linalg.norm(a[:2]-c[:2]),a,c) for a in vv for c in vv),key=lambda x:x[0]);L,a,c=pair
   if L<.35:continue
   T=(c[:2]-a[:2])/L;mid=(c[:2]+a[:2])/2;N=np.array([T[1],-T[0]])
   if np.dot(N,mid-cent[i])<0:N=-N
   side='stone' if np.dot(N,toward)<-.45 and L>5 else 'glass'
   for li in poly.loop_indices:
    v=B[me.loops[li].vertex_index];uv.data[li].uv=(float(offset+np.dot(v[:2]-a[:2],T)),float(v[2]))
   newMat[poly.index]=mats[side];offset+=L;faces+=1
 rows.append((o,old,new,oldMat,newMat,faces))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);on=mode in modes
 for o,old,new,oldMat,newMat,_ in rows:
  o.data.vertices.foreach_set('co',(new if on else old).ravel());o.data.polygons.foreach_set('material_index',newMat if on else oldMat);o.data.update()
 for v in strength:v.outputs[0].default_value=1.0 if mode=='night' else .20 if mode=='dusk' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'modes':sorted(modes),'correctedObjects':[o.name for o,*_ in rows],'physicalTowerFaces':sum(x[-1] for x in rows),'towerFloors':33,'candidateTopsM':r['candidateTopsM'],'candidatePodiumTopM':r['candidatePodiumTopM'],'glassBayEstimateM':3.75,'stoneBayEstimateM':5.7,'limits':'1084 independent roof fit and 1091 podium correction, physical material prior from historic CC BY-SA sources. New faces have inferred side assignment/pitch/lighting. The actual photos are architectural references, not embedded source imagery. Actual independent and translated views required.'}
(p/'north-night-context-1158/scene-hyatt-1170-public.json').write_text(json.dumps(rep,indent=2));print('1170 Hyatt physical twin envelope',rep,flush=True)
