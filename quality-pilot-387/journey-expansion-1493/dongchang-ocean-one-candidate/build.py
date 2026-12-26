"""Ocean One apartment mass and procedural facade replacement candidate.
No pixels from reference photos embedded. Map shape ODbL, factual height bounds
and archive-observed palette; exact floor assignments are hypotheses.
Run from any cwd, NumPy only. X east Y up Z south.
"""
from pathlib import Path
import json, numpy as np, math, hashlib
ROOT=Path(__file__).resolve().parent
BR=ROOT.parent/'dongchang-elevated-passage-candidate'
# Reuse geometry validation and coordinate transform without invoking construction.
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
exec(compile(src,'mesh_and_map_definitions','exec'),globals()|{'__file__':str(BR/'build.py')}) if False else None
__file_saved=__file__
__file__=str(BR/'build.py')
exec(compile(src,'mesh_and_map_definitions','exec'))
__file__=__file_saved
ROOT=Path(__file__).resolve().parent
MAT=[
 dict(name='pale champagne silver facade cladding',rgb=[.68,.68,.63],roughness=.63,metallic=.08),
 dict(name='blue-gray reflective glass',rgb=[.13,.23,.28],roughness=.19,metallic=.37),
 dict(name='blue-gray glass variation A',rgb=[.20,.30,.35],roughness=.20,metallic=.33),
 dict(name='blue-gray glass variation B',rgb=[.10,.18,.24],roughness=.25,metallic=.25),
 dict(name='ivory balcony fascia',rgb=[.74,.74,.69],roughness=.62),
 dict(name='dark balcony reveal',rgb=[.16,.18,.18],roughness=.67),
 dict(name='silvery mullions',rgb=[.46,.48,.46],roughness=.37,metallic=.35),
 dict(name='glass balcony guard',rgb=[.24,.36,.40],roughness=.25,metallic=.25),
 dict(name='weathered roof paving',rgb=[.36,.37,.35],roughness=.82),
 dict(name='pale niche equipment screen',rgb=[.60,.62,.59],roughness=.59),
 dict(name='base stone cladding',rgb=[.32,.33,.31],roughness=.72),
]
records=[
 ('961322841','f0b7bf87-5ee5-47f0-99b3-adcd09b0fe10',39.2923,31,'mapped building named Ocean One serviced apartment No.5'),
 ('961322843','5556f7b7-552e-4617-b0fe-16d73eb5c278',35.69175,36,'western apartment footprint within Ocean One landuse'),
 ('961322842','f148809d-465f-4a44-8e01-81197e3d4cf8',37.5195656,37,'eastern apartment footprint within Ocean One landuse'),
 ('961322844','90510c55-403a-41d1-816f-20e4bdde40f5',35.2997169,39,'southeastern apartment footprint within Ocean One landuse'),
]
def area(p): return .5*np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
def cross2(a,b):return a[0]*b[1]-a[1]*b[0]
def ears(p):
 ids=list(range(len(p)));out=[]
 while len(ids)>3:
  found=False
  for i in range(len(ids)):
   a,b,c=(ids[(i+j)%len(ids)] for j in [-1,0,1]);A,B,C=p[[a,b,c]]
   if cross2(B-A,C-B)<1e-7:continue
   def inside(q):
    return min(cross2(B-A,q-A),cross2(C-B,q-B),cross2(A-C,q-C))>=-1e-8
   if any(inside(p[x]) for x in ids if x not in [a,b,c]):continue
   out.append((a,b,c));ids.pop(i);found=True;break
  assert found,('ear clipping failed',p,ids)
 out.append(tuple(ids));return out
def prism(mesh,p,lo,hi,side=0,top=8,label='prism'):
 if area(p)<0:p=p[::-1]
 n=len(p);cap=ears(p);vs=np.array([[x,y,z]for y in [lo,hi]for x,z in p])
 faces=cap+[(a+n,c+n,b+n)for a,b,c in cap]+[(i,i+n,(i+1)%n+n,(i+1)%n)for i in range(n)]
 mesh.add(vs,faces,[side]*len(cap)+[top]*len(cap)+[side]*n,label)
# Box panels built as validated closed components; orientations clockwise footprint.
rng=np.random.default_rng(921211)
rep=[];m=Mesh()
for wid,ov,old,fl,hyp in records:
 p,ids,t=way(wid);p=p[:-1];p=p if area(p)>0 else p[::-1]
 # Exact polygon shape retained; no arbitrary expansion of tower body.
 ground=BASE;floorH=3.1; H=fl*floorH; roof=ground+H
 v0=len(m.V);f0=len(m.F);c0=len(m.parts)
 prism(m,p,ground,roof,0,8,f'{wid} exact OSM core')
 for e,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
  L=float(np.linalg.norm(b-a));d=(b-a)/L;n=np.array([d[1],-d[0]])
  if L<.6:continue
  def panel(s0,s1,y0,y1,near,far,mi,label):
   if s1-s0<.02 or y1-y0<.02:return
   mid=a+(s0+s1)/2*d+(near+far)/2*n
   m.box(w3(mid,(y0+y1)/2),w3(d*(s1-s0)/2,0),np.array([0,(y1-y0)/2,0]),w3(n*(far-near)/2,0),mi,f'{wid} {label}')
  # Window/glass from actual archive palette: no claim of exact bay count.
  # Short return walls stay cladding, longer main elevations get glazing and ledges.
  panel(0,L,ground+.04,ground+2.75,0,.055,10,'plinth')
  panel(0,L,roof-.28,roof+.9,0,.10,0,'parapet')
  if L<4.0:continue
  margins=.45 if L>9 else .36;usable=L-2*margins
  bays=max(1,round(usable/1.5));bw=usable/bays
  balcony=L>=8
  for k in range(1,fl):
   y=ground+k*floorH
   panel(.04,L-.04,y-.11,y+.13,0,.14,4,'horizontal slab band')
   for j in range(bays):
    l=margins+j*bw
    panel(l+.038,l+bw-.038,y+.18,y+2.80,.035,.09,int(rng.choice([1,2,3],p=[.62,.22,.16])),'glazing')
    panel(l-.028,l+.028,y+.15,y+2.85,.09,.12,6,'vertical mullion')
   panel(L-margins-.03,L-margins+.03,y+.15,y+2.85,.09,.12,6,'edge mullion')
   if balcony:
    # Grouped balcony bays, visibly projecting thin white horizontal bands.
    # Keep corner allowances and omit mapped narrow return walls.
    dep=.58 if L>12 else .40
    panel(margins,L-margins,y-.12,y+.12,.12,dep,4,'projecting balcony fascia')
    panel(margins,L-margins,y+.13,y+.99,dep-.055,dep-.025,7,'inset balcony guard')
    panel(margins,L-margins,y+.99,y+1.04,dep-.06,dep,6,'balcony top rail')
    for j in range(bays+1):
     c=margins+j*bw
     panel(c-.025,c+.025,y+.13,y+1.04,dep-.06,dep,6,'balcony guard post')
 v=np.array(m.V[v0:]);rep.append(dict(osmWay=wid,overtureBuildingID=ov,identification=hyp,existingCNBHHeightM=old,candidateFloors=fl,possibleSourceGroupFloors=[31,40],candidateFloorToFloorM=floorH,candidateCoreHeightM=H,candidateRoofY=roof,footprintXZ=p.tolist(),areaM2=abs(area(p)),boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()],closedComponents=len(m.parts)-c0,triangles=len(m.F)-f0,geometryConfidence='mapped plan only; exact footprint survey not claimed',heightConfidence='estimated from reported 31–40 storeys group, individual assignment and floor spacing not verified'))
stats=m.save(ROOT/'ocean-one-four-towers-candidate.npz')
# Confirm true line-of-sight at two walking stations to map-defined footprint
# (no claim of occlusion by other existing structures).
a=np.load(BR/'engineering-profile-variant/centerline-private-reference.npz')
def pos(st):return np.array([np.interp(st,a['station'],a['xz'][:,0]),np.interp(st,a['station'],a['Y'])+1.65,np.interp(st,a['station'],a['xz'][:,1])])
def bounds(st,r):
 c=pos(st);f=pos(st-13)-c;f[1]=0;f/=np.linalg.norm(f);right=np.cross(f,[0,1,0]);p=np.array(r['footprintXZ'])
 v=np.array([[x,y,z] for y in [BASE,r['candidateRoofY']+.9] for x,z in p])-c
 den=v@f
 fpx=24*768/36
 if np.all(den<=0):return {'behind':True}
 ok=den>1
 u=384+fpx*(v[ok]@right)/den[ok];y=216-fpx*v[ok,1]/den[ok]
 return dict(horizontalPixelBounds=[float(u.min()),float(u.max())],verticalPixelBounds=[float(y.min()),float(y.max())],potentiallyInFrame=bool(u.min()<768 and u.max()>0 and y.min()<432 and y.max()>0))
cams=[dict(stationM=st,cameraXYZ=pos(st).tolist(),towerScreenBounds={r['osmWay']:bounds(st,r)for r in rep})for st in [304.,255.]]
sources=[
 dict(url='https://www.nbd.com.cn/articles/2023-09-28/3039416.html',claim='Ocean One group four buildings/six units, 31–40 floors; individual mapped footprint assignment unverified'),
 dict(url='https://www1.hkexnews.hk/listedco/listconews/sehk/2023/0927/2023092701725.pdf#page=4',claim='owner filing Ocean One target properties 5/6/7, completed 2008–09; construction timing only'),
 dict(url='https://www.openstreetmap.org/way/729214970',claim='Ocean One mapped named landuse; exactly four rectangular apartment footprint groups identified, clubhouse footprints excluded',license='ODbL 1.0; © OpenStreetMap contributors')
]
for j,h in [('042','203044474942ef34aa5074d29593779481035accf4aebfed28aab0e0c1e0b56e'),('044','91349f35638ab19234bc630e482ced0b88306c943dfd835ee75ec9e93482ea43')]:
 fn=ROOT/'source-private'/f'2015-{j}.jpg'; assert hashlib.sha256(fn.read_bytes()).hexdigest()==h
 sources.append(dict(url=f'https://commons.wikimedia.org/wiki/File:Shanghai,_China,_December_2015_-_{j}.JPG',author='Another Believer',date='2015-12-02',license='CC BY-SA 4.0',sha256=h,claim='visible repeated silver-white balcony bands, gray-blue glazing, white cladding; used as visual reference only, no source photo pixels or calibrated facade dimensions embedded'))
out=dict(status='unselected source-informed apartment geometry candidate, not facade photogrammetry',materials=MAT,mesh=stats,towers=rep,cameras=cams,sources=sources,limitations=['Potentially relevant mapped volumes only (not proven all artifacts in actual-1591 renders).','Four individual heights within reported group range, assignment approximate; nominal 3.1m storey height and balcony/mullion layout are not measured.','Existing CNBH 35–39m estimates conflict with group reported 31–40-storey range.','2015 references are outdated for present appearance; do not imply exact current condition.','Clip only these exact existing Overture records after visual test; no generic tower replacement elsewhere.','No actual browser/Blender visual validation or integration performed.'])
(ROOT/'ocean-one-four-towers-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(mesh=stats,camera=cams,towers=[{k:r[k]for k in ['osmWay','candidateCoreHeightM','triangles','areaM2']}for r in rep]),indent=2))
