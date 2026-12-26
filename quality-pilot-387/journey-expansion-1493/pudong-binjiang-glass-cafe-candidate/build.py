"""Named café pavilion exact map footprint, source observed one-storey glass
front, shallow hipped grid roof. No source photos/logos embedded.
"""
from pathlib import Path
import json,numpy as np,math
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;BR=P/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
saved=__file__;__file__=str(BR/'build.py');exec(compile(src,'map_mesh_defs','exec'));__file__=saved;ROOT=Path(__file__).resolve().parent;P=ROOT.parent
code=(P/'dongchang-ocean-one-candidate/build.py').read_text().split('def area(p):',1)[1].split('# Box panels built',1)[0];exec(compile('def area(p):'+code,'prism_defs','exec'))
MAT=[
 dict(name='dark charcoal pavilion frame',rgb=[.068,.087,.084],roughness=.48,metallic=.32),
 dict(name='cool gray reflective tall glass',rgb=[.12,.18,.17],roughness=.17,metallic=.38),
 dict(name='warmer glass variation',rgb=[.20,.22,.18],roughness=.24,metallic=.28),
 dict(name='light gray translucent roof glazing approximation',rgb=[.42,.47,.46],roughness=.32,metallic=.19),
 dict(name='dark roof grid mullions',rgb=[.21,.24,.23],roughness=.43,metallic=.32),
 dict(name='gray stone floor plinth',rgb=[.42,.42,.39],roughness=.82),
 dict(name='warm ochre interior backdrop behind exterior glass',rgb=[.38,.23,.10],roughness=.65),
 dict(name='warm dark fascia',rgb=[.085,.105,.095],roughness=.40,metallic=.20),
 dict(name='green hedge leaves',rgb=[.18,.30,.055],roughness=.90),
 dict(name='deep green hedge leaves',rgb=[.085,.17,.035],roughness=.94),
 dict(name='red-brown mixed clipped hedge leaves',rgb=[.21,.073,.042],roughness=.91),
 dict(name='earth hedge inner shadow',rgb=[.08,.10,.032],roughness=.96),
]
p,nid,t=way('160074079');p=p[:-1];p=p if area(p)>0 else p[::-1];node=N['4760955330'];other=N['842083629']
def inside(q,p):
 x,z=q;xx=p[:,0];zz=p[:,1];return bool(np.sum(((zz>z)!=(np.roll(zz,-1)>z))&(x<(np.roll(xx,-1)-xx)*(z-zz)/(np.roll(zz,-1)-zz+1e-16)+xx))%2)
assert inside(node,p) and not inside(other,p)
# Exact rectangular OSM corners; actual photo shallow hip roof shape.
# Use long axis and convex corners in native mapped geometry.
d=np.roll(p,-1,axis=0)-p;L=np.linalg.norm(d,axis=1);j=int(np.argmax(L));P0=np.roll(p,-j,axis=0)
A,B,C,D=P0;long=float(np.linalg.norm(B-A));width=float(np.linalg.norm(D-A));u=(B-A)/long;v=(D-A)/width
# Single storey human-scale inferred. Base matches previous generic local
# ground datum only; actual lower/upper terrace heights not surveyed.
base=BASE;eave=base+3.35;peak=eave+1.05
m=Mesh();prism(m,P0,base,base+.18,5,5,'exact mapped stone base')
# Avoid opaque building mass behind glass: modest recessed solid backdrop,
# barely visible far interior shell; no walkable interior claimed.
c=p.mean(0);core=c+(p-c)*.88
prism(m,core,base+.18,eave-.32,6,6,'recessed opaque interior backdrop')
# Actual glass facade four sides with dark slender framed panes; bay spacing
# inferred from source photo, no branded nameplate or signage.
rng=np.random.default_rng(4760955330)
for i,(a,b) in enumerate(zip(P0,np.roll(P0,-1,axis=0))):
 dd=b-a;ll=float(np.linalg.norm(dd));dd/=ll;n=np.array([dd[1],-dd[0]])
 def panel(s0,s1,h0,h1,near,far,mi,label):
  mid=a+.5*(s0+s1)*dd+.5*(near+far)*n
  m.box(w3(mid,base+(h0+h1)/2),w3(dd*(s1-s0)/2,0),np.array([0,(h1-h0)/2,0]),w3(n*(far-near)/2,0),mi,label)
 # Thick dark upper fascia, source glass broad full-height window.
 panel(0,ll,2.80,3.35,-.055,.055,7,'dark full-length fascia')
 panel(0,ll,.18,.32,-.055,.055,0,'dark lower frame')
 bays=max(2,round(ll/1.72));bw=ll/bays
 for k in range(bays):
  l=k*bw+.036;r=(k+1)*bw-.036
  panel(l,r,.32,2.80,-.018,.013,int(rng.choice([1,2],p=[.82,.18])),'tall glass pane')
  panel(max(0,l-.055),l+.018,.25,2.85,.012,.055,0,'thin tall window mullion')
  panel(l,r,1.06,1.095,.016,.05,0,'low horizontal division')
 panel(ll-.065,ll,.25,2.85,.012,.055,0,'edge mullion')
# Hipped roof (ridge aligned long axis) as one closed shape. Eave overhang ~0.25m
# from source visual cue; exact roof geometry and construction not known.
AA=A-.22*u-.22*v;BB=B+.22*u-.22*v;CC=C+.22*u+.22*v;DD=D-.22*u+.22*v
span=width+.44;len0=long+.44;ridgeA=AA+u*(span/2)+v*(span/2);ridgeB=BB-u*(span/2)+v*(span/2)
V=[w3(x,eave-.12)for x in [AA,BB,CC,DD]]+[w3(x,eave)for x in [AA,BB,CC,DD]]+[w3(ridgeA,peak),w3(ridgeB,peak)]
F=[(0,1,2,3),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0),(4,8,9,5),(5,9,6),(6,9,8,7),(7,8,4)]
m.add(V,F,[7]*5+[3]*4,'closed source-informed shallow hipped roof')
# Physical gray roof mullion grid aligned in observed hipped geometry:
# roof facets subdivided by nominal rectangular grid projected on sloped plane.
def P3(q,h):return w3(q,h)
# Eaves, hips and ridge metal edges.
for a,b,y0,y1 in [(AA,BB,eave,eave),(BB,CC,eave,eave),(CC,DD,eave,eave),(DD,AA,eave,eave),(AA,ridgeA,eave,peak),(DD,ridgeA,eave,peak),(BB,ridgeB,eave,peak),(CC,ridgeB,eave,peak),(ridgeA,ridgeB,peak,peak)]:
 m.tube(P3(a,y0+.018),P3(b,y1+.018),.035,4,'observed roof perimeter/hip grid trim',rect=True)
for a,b,c0,d0 in [(AA,BB,ridgeB,ridgeA),(DD,CC,ridgeB,ridgeA)]:
 for t0 in np.arange(.12,1,.16):
  x=a+(d0-a)*t0;y=b+(c0-b)*t0;h=eave+(peak-eave)*t0+.025
  m.tube(P3(x,h),P3(y,h),.022,4,'roof grid transverse bars',rect=True)
 ngrid=math.ceil(np.linalg.norm(b-a)/2.0)
 for t0 in np.linspace(.05,.95,ngrid):
  x=a+(b-a)*t0;y=d0+(c0-d0)*t0
  m.tube(P3(x,eave+.028),P3(y,peak+.028),.020,4,'roof grid slope bars',rect=True)
for a,b,c0 in [(AA,DD,ridgeA),(BB,CC,ridgeB)]:
 for t0 in [.25,.50,.75]:
  x=a+(c0-a)*t0;y=b+(c0-b)*t0;h=eave+(peak-eave)*t0+.025
  m.tube(P3(x,h),P3(y,h),.022,4,'hip grid horizontal bars',rect=True)
 for t0 in [.2,.4,.6,.8]:
  x=a+(b-a)*t0;m.tube(P3(x,eave+.028),P3(c0,peak+.028),.019,4,'hip grid longitudinal bars',rect=True)
stats=m.save(ROOT/'mapped-glass-cafe-single-storey.npz')
# Optional planted hedge candidate. Source 2021 actual photo shows clipped green/
# burgundy hedge surrounding lawn along glass facade. Candidate placement only
# where satellite supported vegetation outside footprint and walk clearance.
from PIL import Image
E=P/'elevated-city-1506';sm=json.load(open(E/'sentinel-1507-public.json'));scl=np.array(Image.open(E/'sentinel-city-scl-1507.png'));spt=np.array(Image.open(E/'sentinel-land-support-1511.png'));H,W=scl.shape;xmin,ymin,xmax,ymax=sm['boundsWGS84']
def pix(q):
 lon=O['lon']+q[0]/O['metersPerDegLon'];lat=O['lat']-q[1]/O['metersPerDegLat'];return int((lon-xmin)/(xmax-xmin)*W),int((ymax-lat)/(ymax-ymin)*H)
route=np.load(P/'pudong-paulaner-public-bypass-candidate/upper-291m-greenway-rounded-centerline.npz')['xz']
bank=way('71118583')[0]
hedge=Mesh();centers=[];plantPixels=set();rooms=[]
# Actual photo supports clipped hedge in front of glass, exact offset unknown.
# Use at most one long side and one short return with vegetation support.
# Preserve upper candidate route clear and no plants in actual river polygon.
for i,(a,b) in enumerate(zip(P0,np.roll(P0,-1,axis=0))):
 dd=b-a;ll=np.linalg.norm(dd);dd/=ll;n=np.array([dd[1],-dd[0]])
 # Only two river-facing and adjoining edge(s) with source vegetation.
 if n@np.array([-.72,.72])<-.1:continue
 for t0 in np.arange(.45,ll-.45,.48):
  q=a+t0*dd+1.30*n;px,py=pix(q)
  # Sentinel class4 required; land support is masked over buildings.
  if scl[py,px]!=4 or spt[py,px]!=255 or inside(q,bank) or closest_path(q,route)[0]<3.5:continue
  centers.append(q.tolist());plantPixels.add((px,py));rooms.append(i)
  # Dark inner clipped foliage volumes, densely irregular individually colored
  # small leaf billboards as thin closed ellipsoidal octahedra, not exact species.
  cy=base+.36
  hedge.box(w3(q,cy),w3(dd*.24,0),np.array([0,.30,0]),w3(n*.27,0),11,'clipped hedge inner foliage')
  for _ in range(94):
   phi=rng.uniform(0,2*np.pi);h=rng.uniform(.30,.69);r0=rng.uniform(.82,1.13)
   # concentrated leaf cover on rounded top/vertical edge
   xx=.26*np.cos(phi)*r0;zz=.29*np.sin(phi)*r0
   if rng.random()<.35:xx*=rng.random();zz*=rng.random();h=rng.uniform(.61,.75)
   P2=q+xx*dd+zz*n;C0=w3(P2,base+h);rad=rng.uniform(.024,.047)
   U0=w3(dd*rad,0);V0=w3(n*rad*.72,0);Z0=np.array([0,rad*.40,0])
   vv=[C0+U0,C0+V0,C0-U0,C0-V0,C0+Z0,C0-Z0]
   hedge.add(vv,[(0,1,4),(1,2,4),(2,3,4),(3,0,4),(1,0,5),(2,1,5),(3,2,5),(0,3,5)],int(rng.choice([8,9,10],p=[.49,.37,.14])),'estimated small hedge leaf')
hstats=None
if centers:hstats=hedge.save(ROOT/'optional-photo-style-sentinel-gated-cafe-hedges.npz')
# Prior actual view screen relevance; no current branding certification.
C0=route[40];dv=route[60]-C0;f=np.r_[dv[0],-.12*np.linalg.norm(dv),dv[1]];f/=np.linalg.norm(f);rt=np.cross(f,[0,1,0]);rt/=np.linalg.norm(rt);up=np.cross(rt,f)
V0=np.array([[x,y,z]for y in [base,peak]for x,z in p])-np.r_[C0[0],.58,C0[1]];den=V0@f;assert (den>0).all();xx=384+(23*768/36)*(V0@rt)/den;yy=216-(23*768/36)*(V0@up)/den
report=dict(status='unselected source-observed glass pavilion exact map plan; current tenant identity inferred from map, not a current store survey',osmBuildingWay='160074079',osmCafeNode='4760955330',cafeNodeInsideMappedFootprint=True,ambiguousOlderNeighborCafeNode='842083629',ambiguousOlderNodeOutsideFootprint=True,exactFootprintXZ=P0.tolist(),footprintAreaM2=abs(area(P0)),mappedDimensionsM=[long,width],overtureBuildingID='86cc4c77-0874-4ae7-a9b4-ef22753094eb',existingCNBHHeightM=21.19476318359375,candidateEaveHeightM=eave-base,candidateRidgeHeightM=peak-base,candidateBaseY=base,mesh=stats,materials=MAT,actual1620CameraPotentialScreenBounds=[float(xx.min()),float(yy.min()),float(xx.max()),float(yy.max())],
 optionalHedges=dict(sourceStyle='operator/customer dated photos show low clipped green and reddish hedge outside cafe on grass',sourceSatelliteDateUTC=sm['sourceDateUTC'],sourceSatelliteLicense=sm['license'],attribution=sm['attribution'],sourceVegetationPixelCount=len(plantPixels),hedgeComponentCentersXZ=centers,nominalRunLengthM=len(centers)*.48,nominalHeightM=.75,minimumRouteClearanceM=float(min(closest_path(np.array(q),route)[0]for q in centers))if centers else None,mesh=hstats,limits='Actual hedge position, plant species and arrangement not measured; only source-observed style and broad satellite vegetation gate. Keep optional.'),
 sources=[
 {'url':'https://www.openstreetmap.org/way/160074079','license':'ODbL1.0 © OpenStreetMap contributors','claim':'mapped exact cafe pavilion footprint, unlabelled building'},
 {'url':'https://www.openstreetmap.org/node/4760955330','license':'ODbL1.0 © OpenStreetMap contributors','claim':'Starbucks cafe POI strictly inside this mapped polygon; older mixed POI outside; current tenant not independently checked'},
 {'url':'https://us.trip.com/restaurant/china/shanghai/detail/starbucks-shanghai-binjiang-11144863/','claim':'dated May 6 2021 customer images (0105d120008n3uhsb91FE and 0105r120008n3vigk5A54) show single-storey dark-framed full-height glass, shallow gray hipped grid roof, low clipped hedges; Nov2024 review confirms venue in Fudu Park. Source viewed as factual references only; not acquired or copied.'},
 {'url':'https://www.dianping.com/shop/1901965/photos/album/p7','claim':'listed address Binjiang Avenue south segment leisure facility F4'},
 {'url':'https://www.tripadvisor.com/Restaurant_Review-g308272-d2491428-Reviews-Starbucks_ShangHai_BinJiang-Shanghai.html','claim':'named venue Binjiang Park Fudu riverside glass views and outdoor seating'}
 ], limitations=['Single-storey roof form and colors supported by dated reference; exact roof pitch, dimensions, window layout and base grade estimated. No signage/branding artwork recreated, no source images embedded.','No storefront interior/access/door certification. Neighbor way160074074 ambiguous tenant, deliberately not remodeled.','Location plan and silhouette hypothesis are distinct from visual validation; actual renderer testing pending. No shared scene changes.'])
(ROOT/'mapped-glass-cafe-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items()if k in ['status','mappedDimensionsM','candidateEaveHeightM','candidateRidgeHeightM','mesh','optionalHedges','actual1620CameraPotentialScreenBounds'] and k!='optionalHedges'},indent=2));print('hedges',len(centers),len(plantPixels),hstats)
