"""Restore a source-observed broad west-facing raised terrace at the
north endpoint. Step pitch/slope anchored by three triangulated embedded
lights and supported static stereo. Deck extent and other details inferred
within observed bounds; not a new walkable zone. Preserve existing route.
"""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-plaza-817';T=json.load(open(d/'tracks-818-private.json'));P=np.array([q['worldM'] for q in T[:3]]);O=P[0,[0,2]];E=P[-1,[0,2]]-O;E/=np.linalg.norm(E);N=np.array([-E[1],E[0]])
e=(P[:,[0,2]]-O)@E;ncoord=(P[:,[0,2]]-O)@N;pitch=(e[-1]-e[0])/4;rise=(P[0,1]-P[-1,1])/4
# Each pair of measured lamp centers spans two nosings. Their centers are
# modelled at mid-riser. Seven uniform risers, bounded deck/side geometry.
first=-pitch;deck=P[0,1]+1.5*rise;last=first+6*pitch;bottom=deck-7*rise
nmin=-8.0;nmax=7.35;west=-24.5
def W(a,b,y):
 x,z=O+E*a+N*b;return (float(x),float(-z),float(y))
def mat(name,col,rough,metal=0):
 m=bpy.data.materials.new('819 '+name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
stone=mat('dark physical stair granite',(.095,.10,.105),.56);riser=mat('recessed dark stair riser stone',(.025,.028,.034),.52);lip=mat('worn grey nosing',(.13,.14,.145),.58);side=mat('light grey retaining stone',(.30,.28,.25),.74);rail=mat('dark brushed metal guard',(.045,.05,.05),.36,.65);cap=mat('brushed top handrail',(.10,.115,.12),.26,.7)
# Physical fine aggregate and subtle broad variation, not motion-dependent
# photo projection. Same surfaces work in all lighting modes.
for ma in [stone,riser,lip,side]:
 nt=ma.node_tree;n=nt.nodes;l=nt.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry')
 z=n.new('ShaderNodeTexNoise');z.inputs['Scale'].default_value=78;z.inputs['Detail'].default_value=3;l.new(g.outputs['Position'],z.inputs['Vector'])
 bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.20;bu.inputs['Distance'].default_value=.005;l.new(z.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs['Normal'],b.inputs['Normal'])
 mix=n.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.32;mix.inputs[1].default_value=b.inputs['Base Color'].default_value;l.new(z.outputs['Color'],mix.inputs[2]);l.new(mix.outputs['Color'],b.inputs['Base Color'])
light=mat('warm embedded stair light',(.9,.63,.23),.35)
bs=light.node_tree.nodes.get('Principled BSDF');bs.inputs['Emission Color'].default_value=(1.,.62,.25,1);v=light.node_tree.nodes.new('ShaderNodeValue');v.name='819 mode light strength';light.node_tree.links.new(v.outputs[0],bs.inputs['Emission Strength']);v.outputs[0].default_value=0.
V={};F={}
def poly(mat0,points):
 a=V.setdefault(mat0.name,[]);b=F.setdefault(mat0.name,[]);i=len(a);a.extend(points);b.append(tuple(range(i,i+len(points))))
def box(mat0,a0,a1,b0,b1,y0,y1):
 if min(a1-a0,b1-b0,y1-y0)<=0:return
 q=[W(a,b,y) for y in (y0,y1) for a,b in [(a0,b0),(a1,b0),(a1,b1),(a0,b1)]]
 for j in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:poly(mat0,[q[i] for i in j])
# Platform surface in physical stone slabs. Inferred joint interval.
box(side,west,first,nmin,nmax,bottom-.18,deck-.04)
for a in np.arange(west,first,1.13):
 for b in np.arange(nmin,nmax,.92):
  box(stone,a+.007,min(a+1.13,first)-.007,b+.007,min(b+.92,nmax)-.007,deck-.05,deck)
# Stair tread/risers on the inferred step support, actual light positions
# retained in world. Grout joints transverse across 1.15m stone divisions.
for i in range(7):
 a=first+i*pitch;top=deck-i*rise;low=top-rise
 box(riser,a-.03,a+.018,nmin,nmax,low,top)
 # continuous edge, physically distinct slightly worn granite nosing
 box(lip,a-.045,a+.045,nmin,nmax,top-.028,top+.003)
 if i<6:
  for b in np.arange(nmin,nmax,1.22):
   box(stone,a+.018,a+pitch-.018,b+.006,min(b+1.22,nmax)-.006,low-.035,low)
# Solid retaining wall, raised rim and side railing following measured
# near/far cap direction. This is adjacent scenery not route expansion.
box(side,west,last+.10,nmax,nmax+.30,bottom-.3,deck)
box(lip,west,last+.13,nmax-.04,nmax+.34,deck-.07,deck+.015)
box(side,west-.24,west,nmin,nmax+.30,bottom-.3,deck)
box(lip,west-.29,west+.07,nmin,nmax+.34,deck-.07,deck+.015)
def beam(ma,A,B,r):
 A=np.array(A);B=np.array(B);axis=B-A;L=np.linalg.norm(axis);axis/=L;k=np.array([0.,0.,1.]) if abs(axis[2])<.9 else np.array([1.,0.,0.]);u=np.cross(axis,k);u/=np.linalg.norm(u);v=np.cross(axis,u)
 ring=[]
 for o in (A,B):ring.append([tuple(o+r*(u*math.cos(t)+v*math.sin(t))) for t in np.linspace(0,2*np.pi,10,endpoint=False)])
 for i in range(10):poly(ma,[ring[0][i],ring[0][(i+1)%10],ring[1][(i+1)%10],ring[1][i]])
# Existing sources show dark metal rails with three horizontal bars and
# light top handrail. Keep inferred profile distinct from triangulated lights.
railH=1.21
for a0,a1,b0,b1 in [(west,last+.06,nmax+.15,nmax+.15),(west-.11,west-.11,nmin,nmax+.15)]:
 L=math.hypot(a1-a0,b1-b0);k=math.ceil(L/1.55)
 for j in range(k+1):
  t=j/k;a=a0+(a1-a0)*t;b=b0+(b1-b0)*t
  beam(rail,W(a,b,deck),W(a,b,deck+railH),.032)
 for y in [deck+.29,deck+.54,deck+.79,deck+railH]:
  beam(cap if y>deck+1. else rail,W(a0,b0,y),W(a1,b1,y),.035 if y>deck+1. else .020)
# Three directly measured glowing light positions; extra side-wall fixtures
# are inferred from actual photo appearance, with modest point light pools.
lamps=[]
def add_lamp(a,b,y,why):
 box(light,a-.035,a+.04,b-.10,b+.10,y-.045,y+.045)
 data=bpy.data.lights.new('819 physical stair warm pool '+str(len(lamps)),'POINT');data.color=(1.,.62,.28);data.energy=0.;data.shadow_soft_size=.13;data['dusk']=5.;data['night']=11.;o=bpy.data.objects.new(data.name,data);o.location=W(a+.10,b,y+.07);bpy.context.collection.objects.link(o);lamps.append({'world':list(W(a,b,y)),'basis':why})
for i,point in enumerate(P):add_lamp(float(e[i]),float(ncoord[i]),float(point[1]),'triangulated source light')
for a in [-18,-12,-6,-1.8]:
 add_lamp(a,nmax+.34,deck-.60,'inferred side retaining fixture')
for key,verts in V.items():
 me=bpy.data.meshes.new(key);me.from_pydata(verts,[],F[key]);me.update();o=bpy.data.objects.new(key,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[key]);o.pass_index=8191
# Check proposed stair surfaces against the existing main pedestrian envelope.
# If they approach within 0.10m at an observed route station, report it
# rather than extending permission or silently changing the walk path.
env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Q=np.array([O+E*a+N*b for a in np.linspace(first,last+.15,35) for b in np.linspace(nmin,nmax+.34,180)])
inside=(Q[:,1]>=env[0,0])&(Q[:,1]<=env[-1,0]);edge=np.interp(Q[inside,1],env[:,0],env[:,1]+env[:,2]);minclear=float(np.min(edge-Q[inside,0])) if inside.any() else None
rep={'triangulatedStepLights':len(P),'treadGoingM':float(pitch),'riserHeightM':float(rise),'inferredRisers':7,'deckY':float(deck),'bottomY':float(bottom),'deckWidthM':nmax-nmin,'deckWestwardExtentM':first-west,'faces':sum(len(v) for v in F.values()),'minimumWesternEnvelopeClearanceM':minclear,'limits':'Three step lamp centers directly triangulated; pitch from assumed every-other-step light spacing. Physical deck/risers/guard shape and extent inferred within observed bounds; actual pedestrian access only previous envelope. No photoreal claim; independent render and clearance tests needed.'}
(d/'scene-819-public.json').write_text(json.dumps(rep,indent=2));print('819',rep,flush=True)
