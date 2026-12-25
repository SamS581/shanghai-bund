"""Physical Great Northern Telegraph Building No.7 (OSM 178408810).
Measured source plane and two dome finials, inferred authentic relief,
real mode-specific fixed façade atlases on geometry. Old generic footprint
retained behind reconstructed front; no claim of dense roof/side scan."""
from pathlib import Path
import bpy,math,json,numpy as np
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'telegraph-front-889';r=json.load(open(d/'atlas-892-public.json'));dr=json.load(open(d/'domes-893-public.json'))['tracks'];assert all(q['accepted'] for q in dr.values())
C=np.array(r['centerXZ']);E=np.array(r['eastNormalXZ']);T=np.array(r['alongAxisXZ']);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));tb=Vector((T[0],-T[1],0));lo,hi=r['alongRangeM'];bottom,atlasTop=r['heightRangeM']
def world(e,t,y):return tuple(cb+eb*float(e)+tb*float(t)+Vector((0,0,float(y))))
def sc(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(float,int)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def material(name,col,rough=.72,actual=True,night=.0,metal=0.):
 ma=bpy.data.materials.new('894 '+name);ma.use_nodes=True;m=ma.node_tree;n=m.nodes;l=m.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 geo=n.new('ShaderNodeNewGeometry')
 if rough>.51:
  noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=46.;noise.inputs['Detail'].default_value=3;l.new(geo.outputs['Position'],noise.inputs[0]);b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.10;b.inputs['Distance'].default_value=.012;l.new(noise.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],bs.inputs['Normal'])
 sw=n.new('ShaderNodeValue');sw.name='894 physical night intensity';sw['nightWeight']=night;sw.outputs[0].default_value=0.;bs.inputs['Emission Color'].default_value=(.62,.36,.11,1) if rough>.5 else (.22,.30,.26,1);l.new(sw.outputs[0],bs.inputs['Emission Strength'])
 if actual:
  sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb
  dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=tb
  split=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],split.inputs[0]);uv=n.new('ShaderNodeCombineXYZ');l.new(sc(n,l,'DIVIDE',sc(n,l,'SUBTRACT',dot.outputs['Value'],lo),hi-lo),uv.inputs[0]);l.new(sc(n,l,'DIVIDE',sc(n,l,'SUBTRACT',split.outputs['Z'],bottom),atlasTop-bottom),uv.inputs[1])
  # Fixed native atlas on east-facing geometry only; side and roof PBR.
  fac=n.new('ShaderNodeVectorMath');fac.operation='DOT_PRODUCT';l.new(geo.outputs['True Normal'],fac.inputs[0]);fac.inputs[1].default_value=eb
  gate=sc(n,l,'GREATER_THAN',sc(n,l,'MULTIPLY',fac.outputs['Value'],1.),.32)
  prior=bs.outputs[0]
  for mode,weight in [('day',.64),('dusk',.84),('night',.86)]:
   im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/('dusk-front-896-rgba.png' if mode=='dusk' else f'{mode}-front-900-rgba.png')),check_existing=True);im.extension='CLIP';l.new(uv.outputs[0],im.inputs[0]);q=n.new('ShaderNodeValue');q.name='894 observed '+mode;q['modeWeight']=weight;q.outputs[0].default_value=0.
   em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(sc(n,l,'MULTIPLY',gate,sc(n,l,'MULTIPLY',q.outputs[0],im.outputs['Alpha'])),mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prior=mix.outputs[0]
  l.new(prior,out.inputs['Surface'])
 return ma
stone=material('sandstone native front',(.50,.46,.40),night=.30);trim=material('carved native cornice',(.54,.49,.41),night=.43);side=material('side limestone',(.40,.37,.33),actual=False,night=.12);glass=material('inset bronze glazing',(.035,.05,.049),.31,True,.035,.18);frame=material('dark metal frames',(.035,.028,.021),.45,False,.015);slate=material('dark curved slate roof',(.075,.076,.077),.63,False,.04);lead=material('roof raised ribs and coping',(.14,.139,.135),.52,False,.08);gold=material('small insignia bronze',(.36,.20,.055),.36,False,.1,.6)
# Hide only superseded authored meshes and hide generic front intrusion.
old=[];generic=bpy.data.objects['solid building 178408810'];gm=generic.matrix_world.copy();inv=gm.inverted();orig=[(v.co.copy()) for v in generic.data.vertices];nchanged=0
for v in generic.data.vertices:
 w=gm@v.co;e=(w-cb).dot(eb)
 if e>-2.35:w+=eb*(-2.35-e);nchanged+=1
 if w.z>16.2:w.z=16.2
 v.co=inv@w
generic.data.update();generic['894 oldCoordinates']=[float(c) for v in orig for c in v];generic['894 newCoordinates']=[float(c) for v in generic.data.vertices for c in v.co]
oldHide={}
for o in bpy.data.objects:
 if o.name.startswith('landmark 178408810 part '):
  old.append(o.name);oldHide[o.name]=bool(o.hide_render);o.hide_render=True
assert old
(p/'telegraph-front-889'/'old-894-hide-private.json').write_text(json.dumps(oldHide))
P={};F={}
def meshpoly(label,ma,V):
 k=(label,ma.name);p0=P.setdefault(k,[]);f0=F.setdefault(k,[]);i=len(p0);p0.extend(V);f0.append(tuple(range(i,i+len(V))))
def face(label,ma,e,a,b,y0,y1):
 if b>a+.0001 and y1>y0+.0001:meshpoly(label,ma,[world(e,a,y0),world(e,b,y0),world(e,b,y1),world(e,a,y1)])
def box(label,ma,e0,e1,a,b,y0,y1):
 if b<=a or y1<=y0:return
 V=[world(e,t,y) for y in [y0,y1] for e,t in [(e0,a),(e1,a),(e1,b),(e0,b)]]
 for ff in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:meshpoly(label,ma,[V[j] for j in ff])
def col(label,ma,e,t,y0,y1,r0,r1,N=20):
 V=[world(e+rad*math.cos(a),t+rad*math.sin(a),y) for y,rad in [(y0,r0),(y1,r1)] for a in np.linspace(0,math.tau,N,endpoint=False)]
 for i in range(N):meshpoly(label,ma,[V[i],V[(i+1)%N],V[(i+1)%N+N],V[i+N]])
 # top/bottom closed
 meshpoly(label,ma,V[:N][::-1]);meshpoly(label,ma,V[N:])
# Actual facade window axes at common plane; no wallpaper-only wall.
center=[-4.84,-1.94,.79,3.48,6.17];left=[-11.36,-9.81,-8.14];right=[8.58,10.65,12.48]
axis=left+center+right
wins=[]
# Repeated three upper storeys, middle larger and ground portal.
for row,(y0,y1) in enumerate([(1.40,4.10),(6.44,9.48),(11.82,14.17)]):
 for j,t in enumerate(axis):
  wing=j in [0,1,2,8,9,10];w=(.66 if j in [0,2,8,10] else 1.58 if j in [1,5,9] else 1.08)
  if row==1:w*=1.04
  wins.append((t-w/2,t+w/2,y0,y1,False,2 if w>1.05 else 1,row))
for t,w,arch,ds in [(-9.72,4.05,True,5),(11.23,4.05,True,5),(-4.74,1.22,False,2),(-1.95,1.20,False,2),(.82,1.95,False,3),(3.47,1.20,False,2),(6.12,1.22,False,2)]:
 wins.append((t-w/2,t+w/2,bottom+.18,-.35,arch,ds,-1))
# Masonry grid excluding exact modeled openings, full support behind returns.
front=.08;walltop=15.84
us=sorted(set([lo,hi]+[u for w in wins for u in w[:2]]));ys=sorted(set([bottom,walltop]+[y for w in wins for y in w[2:4]]))
for a,b in zip(us[:-1],us[1:]):
 for y0,y1 in zip(ys[:-1],ys[1:]):
  if any(w[0]<(a+b)/2<w[1] and w[2]<(y0+y1)/2<w[3] for w in wins):continue
  face('front masonry field',stone,front,a,b,y0,y1)
for a,b,y0,y1,arched,div,row in wins:
 e=front-(.57 if row<0 else .38);t=(a+b)/2;w=b-a
 if arched:
  rise=.72;spring=y1-rise;face('base inset glazing',glass,e,a,b,y0,spring)
  arc=[(t+w*.5*math.cos(q),spring+rise*math.sin(q)) for q in np.linspace(0,math.pi,27)]
  for (u,v),(U,V) in zip(arc[:-1],arc[1:]):
   meshpoly('curved inset arch glass',glass,[world(e,t,spring),world(e,u,v),world(e,U,V)])
   meshpoly('curved stone arch infill',stone,[world(front,u,v),world(front,U,V),world(front,U,y1),world(front,u,y1)])
   meshpoly('arch reveal',trim,[world(front,u,v),world(front,U,V),world(e,U,V),world(e,u,v)])
   q=(u-t)/(w*.5);Q=(U-t)/(w*.5)
   meshpoly('raised rusticated stone arch',trim,[world(front+.09,u,v),world(front+.09,U,V),world(front+.09,t+Q*(w*.5+.16),V+.13),world(front+.09,t+q*(w*.5+.16),v+.13)])
  for tt in [a,b]:meshpoly('ground jamb returns',stone,[world(front,tt,y0),world(front,tt,spring),world(e,tt,spring),world(e,tt,y0)])
 else:
  face('true inset window glass',glass,e,a,b,y0,y1)
  for tt in [a,b]:meshpoly('stone jamb returns',trim,[world(front,tt,y0),world(front,tt,y1),world(e,tt,y1),world(e,tt,y0)])
  for y in [y0,y1]:meshpoly('header and sill reveals',trim,[world(front,a,y),world(front,b,y),world(e,b,y),world(e,a,y)])
  box('stone projecting sill',trim,front-.03,front+.14,a-.10,b+.10,y0-.14,y0)
 for t0 in np.linspace(a,b,div+1)[1:-1]:face('window vertical mullions',frame,e+.015,t0-.027,t0+.027,y0,y1-(.26 if arched else 0))
 for f in ([.30,.58] if row<0 else [.53]):face('transom',frame,e+.018,a,b,y0+(y1-y0)*f-.027,y0+(y1-y0)*f+.027)
# True continuous horizontal entablature and shadow lines.
for y0,y1,depth in [(0.55,.75,.20),(.75,1.03,.28),(5.02,5.34,.25),(5.34,5.57,.36),(10.62,10.88,.32),(10.88,11.20,.54),(11.22,11.46,.29),(14.92,15.13,.32),(15.52,15.84,.47)]:
 box('layered horizontal cornice',trim,front-.12,front+depth,lo-.13,hi+.13,y0,y1)
# Engaged columns and paired corner columns centered on actual openings.
for x in [-13.1,-7.25,-6.62,-3.52,-.6,2.15,4.9,7.55,8.12,13.67]:
 for y0,y1,rad in [(5.56,10.58,.25),(11.54,14.88,.18)]:
  e=front+.19;col('solid round engaged shafts',trim,e,x,y0+.22,y1-.24,rad,rad*.87)
  col('column lower collars',trim,e,x,y0+.08,y0+.28,rad*1.21,rad*1.10);box('squared column abaci',trim,front-.13,front+.43,x-rad*1.25,x+rad*1.25,y1-.18,y1)
  for j in range(3):col('layered capital rings',trim,e,x,y1-.34+j*.074,y1-.27+j*.074,rad*.94+j*.035,rad*1.05+j*.028)
# Rusticated broad outer piers and lower divided pediments.
for x in [lo+.42,-6.80,7.62,hi-.42]:
 box('rusticated lower piers',trim,front-.05,front+.19,x-.30,x+.30,bottom,5.06)
 for q in np.linspace(bottom+.25,4.80,13):box('rustication courses',stone,front+.16,front+.22,x-.33,x+.33,q-.026,q+.026)
# Alternating arched/triangular pediments over the observed lower five axes.
def tri(t,w,y0,y1):
 V=[world(e,x,y) for e in [front,front+.23] for x,y in [(t-w/2,y0),(t+w/2,y0),(t,y1)]]
 for f in [(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)]:meshpoly('projecting triangular pediment',trim,[V[j] for j in f])
def archorn(t,w,y0,rise,th=.12):
 a=np.linspace(0,np.pi,23)
 for q,Q in zip(a[:-1],a[1:]):
  V=[world(front+.18,t+(w*.5+dr)*math.cos(k),y0+(rise+dr)*math.sin(k)) for dr,k in [(0,q),(0,Q),(th,Q),(th,q)]]
  meshpoly('raised curved pediment',trim,V)
 for t0 in [t-w*.5,t+w*.5]:box('pediment spring stone',trim,front-.05,front+.28,t0-.10,t0+.10,y0-.10,y0+.08)
for j,t in enumerate(center):
 if j%2==0:tri(t,1.75,4.33,5.04)
 else:archorn(t,1.8,4.38,.63)
for t in [-9.8,10.65]:archorn(t,3.55,4.33,.73,.18)
# Lower entry portico, large curved cap and physical balusters beneath windows.
archorn(.82,4.10,.30,.86,.15)
for x in [-1.10,2.74]:col('entry columns',trim,front+.28,x,bottom+.12,.46,.18,.16,20)
for row,y in [(0,1.00),(1,6.03),(2,11.47)]:
 for a,b,y0,y1,ar,di,j in wins:
  if j!=row:continue
  for k in np.linspace(a+.10,b-.10,max(3,int((b-a)/.15))):
   col('individual stone balustrade',trim,front+.08,float(k),y,y+.36,.046,.065,10)
  box('balustrade coping',trim,front,front+.18,a-.05,b+.05,y+.35,y+.44)
# Massive side returns and mapped rear remain; actual front joins rear mass.
for a in [lo,hi]:
 meshpoly('solid side returns',side,[world(front,a,bottom),world(-4.9,a,bottom),world(-4.9,a,16),world(front,a,16)])
box('central roof deck',side,-7.7,front,lo,hi,15.84,16.45)
# Central dark mansard roof and dormers; visible source silhouette approx.
rooflo=-6.95;roofhi=8.0
v=[world(e,t,y) for e,t,y in [(front,rooflo,16.45),(front,roofhi,16.45),(-2.5,roofhi,18.08),(-2.5,rooflo,18.08),(-7.0,rooflo,16.45),(-7.0,roofhi,16.45)]]
for f in [(0,1,2,3),(3,2,5,4),(0,3,4),(1,5,2),(0,4,5,1)]:meshpoly('solid central mansard',slate,[v[j] for j in f])
for t in np.linspace(-5.75,6.95,6):
 box('small roof dormer body',lead,-.42,-.10,t-.43,t+.43,16.7,17.70)
 face('dormer glazing',glass,-.095,t-.24,t+.24,16.92,17.55)
 # short curved cap ornament
 box('small dormer roof cap',lead,-.50,-.04,t-.48,t+.48,17.66,17.84)
# Two physical helmet-shaped end roofs at triangulated finial axes.
for name,q in dr.items():
 e,t,y=q['facadeLocalEAlongHeightM'];R=3.82 if name=='leftHighFinial' else 3.70;domeBase=y-2.78
 # Front arched gable screen behind top storey, with oval recessed detail.
 box('end pavilion masonry',trim,-6.0,front,t-R,t+R,15.83,domeBase-.12)
 archorn(t,6.7,15.75,1.66,.22)
 # Oval window as actual dark inset geometric ellipse.
 V=[world(front+.12,t+.64*math.cos(a),16.55+.31*math.sin(a)) for a in np.linspace(0,math.tau,32,endpoint=False)];meshpoly('oval gable inset',glass,V)
 for a,b in zip(np.linspace(0,math.tau,33)[:-1],np.linspace(0,math.tau,33)[1:]):
  meshpoly('oval stone reveal ring',trim,[world(front+.15,t+rr*math.cos(k),16.55+rh*math.sin(k)) for rr,rh,k in [(.64,.31,a),(.64,.31,b),(.75,.39,b),(.75,.39,a)]])
 # Octagonal broad cap over the measured dome center, compatible visible
 # profile; bulging roof gradually closes at actual fitted high point.
 N=64;profile=[(0.,1.00),(.27,.985),(.62,.94),(1.0,.84),(1.46,.68),(1.92,.46),(2.25,.24),(2.38,.08)]
 for (dy0,rr0),(dy1,rr1) in zip(profile[:-1],profile[1:]):
  for j in range(N):
   a=j*math.tau/N;b=(j+1)*math.tau/N
   V=[world(e+R*rr*.96*math.cos(z),t+R*rr*math.sin(z),domeBase+dy) for rr,dy,z in [(rr0,dy0,a),(rr0,dy0,b),(rr1,dy1,b),(rr1,dy1,a)]]
   meshpoly('curved solid slate helmet roof',slate,V)
   if j%4==0:
    # Thin metal rib with distinct silhouette; geometry not color-only.
    zz=a+.018;V=[world(e+(R*rr+.045)*.96*math.cos(z),t+(R*rr+.045)*math.sin(z),domeBase+dy+.015) for rr,dy,z in [(rr0,dy0,a),(rr0,dy0,zz),(rr1,dy1,zz),(rr1,dy1,a)]]
    meshpoly('standing seams on curved slate',lead,V)
 col('roof finial stem',lead,e,t,y-.41,y-.16,.065,.055,12);col('measured high finial globe',lead,e,t,y-.22,y+.08,.13,.09,16)
# Real front crest approximated physical bronze backing; actual appearance in atlas.
# Group faces by role/material to avoid thousands of objects.
objects=[]
for (label,mn),v in P.items():
 me=bpy.data.meshes.new('894 '+label);me.from_pydata(v,[],F[(label,mn)]);me.update();o=bpy.data.objects.new('894 '+label,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[mn]);objects.append(o.name);o.pass_index=894
 if label in ('curved solid slate helmet roof','solid round engaged shafts','standing seams on curved slate'):
  for f in me.polygons:f.use_smooth=True
rep={'identity':'Great Northern Telegraph Building / Bangkok Bank No.7, OSM 178408810','measuredPlaneWidthM':hi-lo,'physicalWindowOpenings':len(wins),'physicalObjectGroups':len(objects),'physicalFaces':sum(map(len,F.values())),'recessedGenericVertices':nchanged,'hiddenOldAuthoredObjects':len(old),'domeFinialHeightsM':[q['worldM'][1] for q in dr.values()],'modes':['day','dusk','night'],'limits':'Measured native plane and roof finials, authored approximate side and structural relief; fixed source-gated texture. Physical care and independent actual scene tests required. Original mapped rear retained.'};(d/'scene-894-public.json').write_text(json.dumps(rep,indent=2));print('894',rep,flush=True)
