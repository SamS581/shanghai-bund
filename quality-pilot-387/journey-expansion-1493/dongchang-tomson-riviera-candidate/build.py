"""Four actual Tomson Riviera mapped tower groups, detailed estimated balconies.
No protected image pixels embedded. Source archive informs visible form/colors;
source owner factual storeys and balcony dimensions, exact layout not surveyed.
"""
from pathlib import Path
import numpy as np, json, math
ROOT=Path(__file__).resolve().parent; BR=ROOT.parent/'dongchang-elevated-passage-candidate'
SRC=ROOT.parent/'dongchang-ocean-one-candidate/build.py'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
saved=__file__;__file__=str(BR/'build.py')
exec(compile(src,'mesh_defs','exec'))
__file__=saved;ROOT=Path(__file__).resolve().parent
# Reuse polygon ear clipping; no other generation runs.
code=SRC.read_text().split('def area(p):',1)[1].split('# Box panels built',1)[0]
exec(compile('def area(p):'+code,'prism_defs','exec'))
MAT=[
 dict(name='warm amber limestone-aluminum cladding',rgb=[.67,.59,.44],roughness=.56,metallic=.08),
 dict(name='recessed cool-gray balcony glazing',rgb=[.16,.22,.23],roughness=.18,metallic=.36),
 dict(name='cool blue-gray glass lighter panel',rgb=[.24,.30,.30],roughness=.22,metallic=.31),
 dict(name='dark recessed glazing',rgb=[.09,.14,.15],roughness=.25,metallic=.21),
 dict(name='cream pale projecting floor fascia',rgb=[.78,.71,.55],roughness=.53,metallic=.06),
 dict(name='dark underside balcony',rgb=[.37,.33,.27],roughness=.70),
 dict(name='warm silver-gray window mullion',rgb=[.53,.51,.42],roughness=.40,metallic=.22),
 dict(name='tinted continuous balcony glass rail',rgb=[.25,.33,.32],roughness=.21,metallic=.25),
 dict(name='gray roof paving',rgb=[.38,.36,.32],roughness=.80),
 dict(name='light champagne crown',rgb=[.77,.70,.55],roughness=.58),
 dict(name='warm dark stone ground-floor surround',rgb=[.29,.27,.23],roughness=.75),
]
rec=[
 ('964405390','12966760','def01164-8f17-4351-86c2-96fb0574305d',36.36248,40,'river-facing smaller tower, A or D uncertain'),
 ('964405395','12966761','f2c5bde4-10b3-43b6-8e35-c8e954b12b6e',38.50920,40,'river-facing smaller tower, A or D uncertain'),
 ('964405391',None,'fe0aac45-669a-43d9-bbc0-9f47a2dd1f9d',39.69342,44,'rear larger tower, B or C uncertain'),
 ('964405392',None,'5eb962b7-064d-4221-a04d-97e7fc5b96a2',39.72718,44,'rear larger tower, B or C uncertain')]
m=Mesh();res=[];rng=np.random.default_rng(15033)
# Closed ring between inner and outer polygon; outer floor profile exactly follows OSM.
def ring(mesh,p,q,lo,hi,material,label):
 n=len(p);V=np.array([[x,y,z]for y in (lo,hi) for pp in (p,q)for x,z in pp])
 F=[]
 for j in range(n):
  k=(j+1)%n
  F.extend([(j,k,k+n,j+n),(j+2*n,j+3*n,k+3*n,k+2*n),(j,j+2*n,k+2*n,k),(j+n,k+n,k+3*n,j+3*n)])
 mesh.add(V,F,material,label)
for wid,rel,ov,old,floors,ident in rec:
 p,ids,t=way(wid);p=p[:-1];p=p if area(p)>0 else p[::-1]
 # Measured OSM outline assumed outside balcony/shell. Body scaled inwards;
 # exact exterior/inset relation not explicitly mapped. 2–3m balcony design source.
 c=p.mean(0);fac=.83;inner=c+(p-c)*fac
 # For front/rear towers use 3.4m nominal storey height, approximate 153m max crown.
 floorH=3.4;roof=BASE+floors*floorH;v0=len(m.V);f0=len(m.F);c0=len(m.parts)
 prism(m,inner,BASE,roof,0,8,f'{wid} inset solid tower body')
 # Ground storey exact outer outline keeps mapped podium, but entry canopies omitted.
 prism(m,p,BASE,BASE+4.1,10,8,f'{wid} low base')
 for k in range(1,floors):
  y=BASE+k*floorH
  ring(m,p,inner,y-.13,y+.15,4,f'{wid} continuous slab per mapped curved shell')
 # Broad projecting roof lip approximates observed cream crown.
 outer=c+(p-c)*1.045
 prism(m,outer,roof-.42,roof+.36,9,8,f'{wid} crown broad eave')
 prism(m,c+(inner-c)*.94,roof+.36,roof+2.6,9,8,f'{wid} modest top volume')
 for e in range(len(p)):
  A=inner[e];B=inner[(e+1)%len(p)];d=B-A;L=float(np.linalg.norm(d));d/=L;n=np.array([d[1],-d[0]])
  if L<.35:continue
  # Inner facade: glass and occasional light wall ribs. Wide curves use multiple segments.
  def panel(s0,s1,y0,y1,near,far,mi,label,aa=A,dd=d,nn=n):
   if s1-s0<.015:return
   q=aa+(s0+s1)/2*dd+(near+far)/2*nn
   m.box(w3(q,(y0+y1)/2),w3(dd*(s1-s0)/2,0),np.array([0,(y1-y0)/2,0]),w3(nn*(far-near)/2,0),mi,f'{wid} {label}')
  # Visible curved vertical glazing behind balconies; segment counts estimated.
  bays=max(1,round(L/1.58));bw=L/bays
  oa=p[e];ob=p[(e+1)%len(p)];od=(ob-oa);oL=float(np.linalg.norm(od));od/=oL;on=np.array([od[1],-od[0]])
  for k in range(1,floors):
   y=BASE+k*floorH
   for j in range(bays):
    l=j*bw
    panel(l+.048,l+bw-.048,y+.25,y+3.10,.013,.065,int(rng.choice([1,2,3],p=[.63,.31,.06])),'glazing')
    panel(l-.028,l+.028,y+.19,y+3.15,.065,.11,6,'narrow vertical mullion')
   # Top rail and glass edge follow actual mapped polygon edge, minimal extra extrusion.
   panel(.005,oL-.005,y+.15,y+1.12,-.075,-.045,7,'curved balcony balustrade',oa,od,on)
   panel(0,oL,y+1.12,y+1.19,-.085,-.025,6,'balcony rail',oa,od,on)
   panel(.008,.065,y+.15,y+1.19,-.084,-.024,6,'rail segment joint',oa,od,on)
   # Wider pale pilasters at selected architectural edge breaks.
   if L>3 and e%3==0:
    panel(.02,.32,y+.16,y+3.2,.06,.20,0,'selected vertical cladding strip')
 v=np.array(m.V[v0:]);
 res.append(dict(osmWay=wid,relation=rel,identity=ident,overtureBuildingID=ov,existingCNBHHeightM=old,estimatedFloors=floors,floorToFloorMAssumed=floorH,candidateCoreHeightM=floors*floorH,candidateTopHeightM=floors*floorH+2.6,exactMappedOuterFootprintXZ=p.tolist(),insetBodyFootprintXZ=inner.tolist(),mappedFootprintAreaM2=abs(area(p)),actualBalconyInsetMByVertex=np.linalg.norm(p-inner,axis=1).tolist(),boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()],triangles=len(m.F)-f0,closedComponents=len(m.parts)-c0,roofOverhangHypothesisScale=1.045))
stats=m.save(ROOT/'tomson-riviera-four-towers-unselected.npz')
# Source camera line projection for 304/255, exact prior camera (pitch offset -.12).
a=np.load(BR/'engineering-profile-variant/centerline-private-reference.npz')
def path(st):return np.array([np.interp(st,a['station'],a['xz'][:,0]),np.interp(st,a['station'],a['Y']),np.interp(st,a['station'],a['xz'][:,1])])
cams=[]
for st in [304,255]:
 c=path(st)+[0,1.65,0];f=path(st-13)-path(st);f[1]-=.12;f/=np.linalg.norm(f);rt=np.cross(f,[0,1,0]);rt/=np.linalg.norm(rt);u=np.cross(rt,f)
 b=[]
 for r in res:
  p=np.array(r['exactMappedOuterFootprintXZ']);v=np.array([[x,y,z]for y in [BASE,BASE+r['candidateTopHeightM']]for x,z in p])-c
  dd=v@f;ok=dd>0.1
  if not ok.any():b.append(dict(osmWay=r['osmWay'],behind=True));continue
  xx=384+512*(v[ok]@rt)/dd[ok];yy=216-512*(v[ok]@u)/dd[ok]
  b.append(dict(osmWay=r['osmWay'],horizontalPixelBounds=[float(xx.min()),float(xx.max())],verticalPixelBounds=[float(yy.min()),float(yy.max())],potentiallyInFrame=bool(xx.min()<768 and xx.max()>0 and yy.min()<432 and yy.max()>0)))
 cams.append(dict(stationM=st,actual1591CameraXYZ=c.tolist(),estimatedTowerBounds=b))
report=dict(status='unselected source-informed curved tower geometry; no render validation',materials=MAT,mesh=stats,towers=res,actualCameraProjection=cams,
 sources=[
  {'url':'https://www.tomson.com.hk/file/announcement/eng/E_Ann_20060703.pdf#page=1','claim':'primary owner confirms four riverfront residential towers, 40–44 floors; 220 units, total gross floor area ~142000m²'},
  {'url':'https://en.tomson-group.com/product/20.html','claim':'primary owner describes A/D as single unit per floor, balconies 20–34m wide 2–3m deep; exact face widths and unit mapping not provided'},
  {'url':'https://m.fang.com/esf/sh/3_428739525.html?source_page=13','claim':'secondary estate listing identifies front A/D smaller and rear B/C larger, front-lower rear-higher layout, highest reported 153m; not survey'},
  {'url':'https://sh.58.com/xinfang/loupan/58806112.html','claim':'secondary property listing two 40-floor and two 44-floor towers'},
  {'url':'https://commons.wikimedia.org/wiki/File:Shanghai,_China,_December_2015_-_042.JPG','author':'Another Believer','date':'2015-12-02','license':'CC BY-SA 4.0','sourceHash':'203044474942ef34aa5074d29593779481035accf4aebfed28aab0e0c1e0b56e','claim':'visible four curved warm cream/amber apartment towers, horizontal continuous ledges; visual reference only no pixel derivatives embedded'},
  {'url':'https://www.openstreetmap.org/way/729214969','license':'ODbL 1.0; © OpenStreetMap contributors','claim':'named landuse includes two smaller and two larger main mapped footprints; smaller represented by multipolygon relations; small distinct entry portions excluded from towers'}
 ],
 limitations=['Approximate heights using reported storeys and nominal 3.4m floor height plus 2.6m crown. A/B/C/D identity by individual map footprint not verified.','Inward scaled body and full outer curved ledge rings approximate real balcony volumes; source balcony dimensions support scale but no actual bay/edge survey.','Only exact four tower volumes; nearby unnamed ways 964405396/397/398/399 not assigned to towers, no unsupported replacement.','No actual render, no alteration of shared scene.'])
(ROOT/'tomson-riviera-four-towers-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(mesh=stats,cams=cams),indent=2))
