"""Adjust near northern side wall using two multi-view measured embedded
lamp centers. Place fixed warm rectangular fixtures and outward/downward
estimated light pools at measured positions. One less certain farther
lamp kept as an inferred interval, not a measured claim.
"""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-stair-surfaces-832'
A=json.load(open(d/'bake-832-private.json'));D=json.load(open(p/'north-plaza-817/scene-819-public.json'));Q=json.load(open(d/'wall-lamps-834-private.json'))
O=np.array(A['axisOrigin']);E=np.array(A['axisE']);N=np.array(A['axisN']);pitch=A['pitchM'];first=-pitch;last=first+6*pitch;deck=D['deckY'];bottom=D['bottomY']
def loc(a,b,y):
 x,z=O+E*a+N*b;return (float(x),float(-z),float(y))
obs=[]
for q in Q:
 x,y,z=q['worldM'];v=np.array([x,z])-O
 if q['selected']:obs.append([float(v@E),float(v@N),float(y)])
slope,intercept=np.polyfit(np.array(obs)[:,0],np.array(obs)[:,1],1)
def outer(a):return float(np.clip(slope*a+intercept,7.92,9.25))
# Keep all modifications outside validated walking envelope.
env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);S=np.array([O+E*a+N*outer(a) for a in np.linspace(-24.5,last+.16,100)]);inside=(S[:,1]>=env[0,0])&(S[:,1]<=env[-1,0]);edge=np.interp(S[inside,1],env[:,0],env[:,1]+env[:,2]);margin=float(np.min(edge-S[inside,0])) if inside.any() else None
assert margin is None or margin>.12
# Wider retaining cap/wall. Geometric line through the two lamp positions;
# far extent remains inferred bounded behind the existing platform.
V=[];F=[]
for a,b in zip(np.linspace(-24.5,last+.16,31)[:-1],np.linspace(-24.5,last+.16,31)[1:]):
 # The actual lamp row is the visible outside wall normal; 824 guard already
 # exists just inside it. Avoid any wall extension inside walking corridor.
 if max(outer(a),outer(b))<8.30:continue
 q=[loc(a,8.25,bottom-.20),loc(b,8.25,bottom-.20),loc(b,outer(b)-.018,bottom-.20),loc(a,outer(a)-.018,bottom-.20),loc(a,8.25,deck-.015),loc(b,8.25,deck-.015),loc(b,outer(b)-.018,deck-.015),loc(a,outer(a)-.018,deck-.015)]
 i=len(V);V.extend(q);F.extend([tuple(i+j for j in f) for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
me=bpy.data.meshes.new('835 measured-aligned side outer wall');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('835 measured-aligned side outer wall',me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials['819 light grey retaining stone'])
# Remove only four old inferred side wall point lights; keep three directly
# measured stair tread lights. They are distinguishable by creation index.
hidden=[]
for ob in bpy.data.objects:
 if ob.name.startswith('819 physical stair warm pool '):
  try:i=int(ob.name.split()[-1])
  except ValueError:continue
  if i>=3:ob.hide_render=True;ob.data.energy=0;hidden.append(ob.name)
# Lens geometry, rectangular housing with physical warm glow; estimated
# output rather than claimed photometry. Place beyond the wall face.
mat=bpy.data.materials.new('835 embedded measured retaining lamp');mat.use_nodes=True;n=mat.node_tree.nodes;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.9,.67,.30,1);bs.inputs['Emission Color'].default_value=(1,.59,.18,1)
v=n.new('ShaderNodeValue');v.name='835 wall lamp mode';v.outputs[0].default_value=0;mat.node_tree.links.new(v.outputs[0],bs.inputs['Emission Strength'])
def lamp(a,b,y,tag):
 v=[loc(a+da,b+db,y+dy) for dy in (-.065,.065) for da,db in [(-.105,.006),(.105,.006),(.105,.042),(-.105,.042)]]
 f=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 me=bpy.data.meshes.new('835 wall light housing '+tag);me.from_pydata(v,[],f);me.update();o=bpy.data.objects.new(me.name,me);bpy.context.collection.objects.link(o);me.materials.append(mat)
 la=bpy.data.lights.new('835 outward warm step pool '+tag,'AREA');la.shape='RECTANGLE';la.size=.22;la.size_y=.10;la.color=(1.,.57,.19);la.energy=0.;la['dusk']=34.;la['night']=48.
 ob=bpy.data.objects.new(la.name,la);ob.location=loc(a,b+.075,y-.07);direction=Vector((N[0],-N[1],-.92));ob.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();bpy.context.collection.objects.link(ob)
for i,(a,b,y) in enumerate(obs):lamp(a,b,y,f'measured-{i}')
# Farther two approximate regular examples; geometry only, not asserted true
# feature positions. Near third candidate aligns with the measured line.
for i,a in enumerate([-5.65,-9.1,-12.55,-16.0]):lamp(a,outer(a),float(np.mean([q[2] for q in obs])),f'inferred-{i}')
r={'measuredLamps':len(obs),'inferredFurtherLamps':4,'wallSlopeNPerA':float(slope),'wallInterceptN':float(intercept),'minimumWesternEnvelopeClearanceM':margin,'hiddenPreviousInferredLights':hidden,'limits':'Two observed wall luminaires triangulated from three source cameras with fourth reserved. Wall outer line inferred from near lamp strip; farther fixtures and light power approximate. No new walk access; no measured lux claim.'};(d/'apply-835-public.json').write_text(json.dumps(r,indent=2));print('835',r,flush=True)
