"""Actual Paulaner Binjiang mapped pavilion; source operator visual factual
reference, not photo pixels. Correct the 23.46m erroneous CNBH height.
No commercial logo reproduction, no interior/access or terrace seats invented.
"""
from pathlib import Path
import numpy as np,json,math
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;BR=P/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
sv=__file__;__file__=str(BR/'build.py');exec(compile(src,'map_mesh_defs','exec'));__file__=sv;ROOT=Path(__file__).resolve().parent;P=ROOT.parent
code=(P/'dongchang-ocean-one-candidate/build.py').read_text().split('def area(p):',1)[1].split('# Box panels built',1)[0];exec(compile('def area(p):'+code,'prism_defs','exec'))
MAT=[
 dict(name='ochre orange stucco main exterior',rgb=[.56,.295,.10],roughness=.80),
 dict(name='deep reddish brown tile roof',rgb=[.10,.048,.042],roughness=.81),
 dict(name='warm off-white gable fascia',rgb=[.76,.70,.57],roughness=.67),
 dict(name='dark black-brown aluminum mullion',rgb=[.071,.067,.060],roughness=.37,metallic=.24),
 dict(name='reflective dusk blue-gray glass',rgb=[.12,.15,.17],roughness=.17,metallic=.39),
 dict(name='slightly warm gray glass',rgb=[.19,.20,.18],roughness=.22,metallic=.30),
 dict(name='warm dark wooden lower frame',rgb=[.20,.092,.043],roughness=.65),
 dict(name='stone plinth',rgb=[.39,.37,.32],roughness=.87),
 dict(name='bronze dark circular vent',rgb=[.15,.12,.082],roughness=.45,metallic=.26),
 dict(name='warm fixture pale shade',rgb=[.72,.65,.46],roughness=.42),
 dict(name='dark reddish tile variation',rgb=[.135,.066,.051],roughness=.76),
]
raw,nids,tags=way('160074088');raw=raw[:-1];node=N['784179440'];origin=raw[0];u=(raw[1]-raw[0]);u/=np.linalg.norm(u);v=np.array([-u[1],u[0]])
local=np.column_stack([(raw-origin)@u,(raw-origin)@v]);assert abs(area(local))>500
def glob(q):return origin+np.asarray(q)[...,0,None]*u+np.asarray(q)[...,1,None]*v
def W(q,y):return w3(glob(q),y)
def inside(q,p):
 x,z=q;xx=p[:,0];zz=p[:,1];return bool(np.sum(((zz>z)!=(np.roll(zz,-1)>z))&(x<(np.roll(xx,-1)-xx)*(z-zz)/(np.roll(zz,-1)-zz+1e-16)+xx))%2)
assert inside(node,raw),'mapped pub not in footprint'
def clip(poly,xcut,keepgreater):
 out=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  aok=(a[0]>=xcut-1e-9)if keepgreater else(a[0]<=xcut+1e-9);bok=(b[0]>=xcut-1e-9)if keepgreater else(b[0]<=xcut+1e-9)
  if aok:out.append(a)
  if aok!=bok:
   if abs(b[0]-a[0])>1e-10:
    f=(xcut-a[0])/(b[0]-a[0]);out.append(np.array([xcut,a[1]+f*(b[1]-a[1])]))
 q=np.asarray(out,float)
 if len(q)<3:return np.empty((0,2))
 q=q[np.r_[True,np.linalg.norm(np.diff(q,axis=0),axis=1)>1e-7]]
 if len(q)>1 and np.linalg.norm(q[0]-q[-1])<1e-7:q=q[:-1]
 return q
# Single-storey eave/ridge height inferred from owner gallery human-scale cues;
# ground adjacent lower route unknown absolute grade. Keep adopt baseline.
base=BASE;eave=base+3.65;peak=eave+2.35;xm=local[:,0].min();xM=local[:,0].max();range0=xM-xm;knots=np.linspace(xm,xM,5);roofk=np.array([eave,peak,eave,peak,eave])
m=Mesh()
# Exact mapped footprint body, no free-standing generic rectangular mass.
P0=raw if area(raw)>0 else raw[::-1]
prism(m,P0,base,base+.32,7,7,'mapped stone ground plinth')
prism(m,P0,base+.32,eave,0,0,'single-storey mapped ochre exterior shell')
# Single-storey twin gable envelope piecewise clipped to exact mapped plan.
# Clip roof into four pitch surfaces to avoid stretching roof across missing footprint.
roofareas=[];roofpolys=[]
for i,(a,b) in enumerate(zip(knots[:-1],knots[1:])):
 q=clip(clip(local,a,True),b,False)
 assert len(q)>=3
 g=glob(q)
 if area(g)<0:q=q[::-1];g=g[::-1]
 n=len(q);y=np.interp(q[:,0],knots,roofk)
 # Solid roof/gable volume from eave and roof slope, trim at eave to avoid zero thickness.
 lo=eave-.065;assert np.min(y-lo)>.02
 cap=ears(g);vv=np.array([[x,lo,z]for x,z in g]+[[x,float(h),z]for (x,z),h in zip(g,y)])
 fs=cap+[(i0+n,k0+n,j0+n)for i0,j0,k0 in cap]+[(j,j+n,(j+1)%n+n,(j+1)%n)for j in range(n)]
 m.add(vv,fs,[0]*len(cap)+[1]*len(cap)+[0]*n,f'clipped ochre gable section {i+1} with dark roof')
 roofareas.append(abs(area(g)));roofpolys.append(q)
 # Thin tile battens following actual roof slope and footprint clipping. No
 # source pixels; nominal geometry creates red tile rhythm seen in gallery.
 # Tile rows aligned parallel ridge (v), each crosses polygon where cut.
 for x0 in np.arange(a+.10,b-.02,.30):
  hits=[]
  for A,B in zip(q,np.roll(q,-1,axis=0)):
   if (A[0]<=x0<B[0])or(B[0]<=x0<A[0]):
    f=(x0-A[0])/(B[0]-A[0]);hits.append(A[1]+f*(B[1]-A[1]))
  hits.sort();h=float(np.interp(x0,knots,roofk))+.045
  for z0,z1 in zip(hits[::2],hits[1::2]):
   if z1-z0<.06:continue
   m.tube(W([x0,z0],h),W([x0,z1],h),.036,10,f'nominal tile-course raised ridge',rect=True)
# External roof perimeter white fascia follows exact footprint edge and piecewise pitch.
for i,(a,b) in enumerate(zip(local,np.roll(local,-1,axis=0))):
 ds=b-a;L=float(np.linalg.norm(ds));f=[0.,1.]
 if abs(ds[0])>1e-8:
  for k in knots[1:-1]:
   g=(k-a[0])/ds[0]
   if 0<g<1:f.append(g)
 f=sorted(f)
 for z,w in zip(f[:-1],f[1:]):
  A=a+z*ds;B=a+w*ds;h0=np.interp(A[0],knots,roofk);h1=np.interp(B[0],knots,roofk)
  m.tube(W(A,h0+.025),W(B,h1+.025),.084,2,'off-white roof edge trim',rect=True)
# Vertical glazing on public river-facing and side walls. Actual broad panes,
# thin dark grid and ochre masonry piers are seen in operator gallery.
rng=np.random.default_rng(784179440);river=np.array([-.8,.6]);river/=np.linalg.norm(river)
p=P0
for j,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 dd=b-a;L=float(np.linalg.norm(dd));dd/=L;n=np.array([dd[1],-dd[0]])
 def pnl(s0,s1,h0,h1,near,far,mat,label):
  if s1-s0<.025:return
  c=a+(s0+s1)/2*dd+(near+far)/2*n
  m.box(w3(c,base+(h0+h1)/2),w3(dd*(s1-s0)/2,0),np.array([0,(h1-h0)/2,0]),w3(n*(far-near)/2,0),mat,label)
 # Bright white horizontal trim visible below eaves.
 pnl(0,L,3.27,3.36,0,.065,2,'cream narrow eave wall trim')
 if L<2.6:continue
 riverward=float(n@river)>.25
 # Side glazing supported by gallery. Inland facade remains largely ochre;
 # no actual entry/door inferred. Avoid inventing storefront navigation.
 if not riverward and j%2:continue
 left=.40;right=L-.40;spans=max(1,round((right-left)/3.3));span=(right-left)/spans
 for k in range(spans):
  l=left+k*span+.11;r=left+(k+1)*span-.11
  if r-l<.40:continue
  # lower and upper window area 0.5–3.05, horizontal transom ~2.04.
  pnl(l,r,.48,3.05,.013,.055,int(rng.choice([4,5],p=[.72,.28])),'reflective tall glass panel')
  pnl(l-.028,l+.028,.45,3.09,.055,.105,3,'dark glass perimeter left')
  pnl(r-.028,r+.028,.45,3.09,.055,.105,3,'dark glass perimeter right')
  for h in [.48,1.46,2.26,3.05]:
   pnl(l,r,h-.028,h+.028,.056,.105,3,'dark horizontal glazing division')
  nv=max(1,round((r-l)/.76))
  for ii in range(1,nv):
   a0=l+(r-l)*ii/nv;pnl(a0-.022,a0+.022,.48,3.05,.055,.105,3,'dark vertical mullion')
  pnl(l,r,.32,.47,0,.07,6,'dark wooden/glazed sill below tall facade')
 # Small dark wall fixtures near piers (source gallery lamps). No light output calibrated.
 if riverward:
  for k in range(spans+1):
   ss=min(L-.23,max(.23,left+k*span));c=a+ss*dd+.10*n
   m.tube(w3(c,base+2.98),w3(c+.22*n,base+3.08),.025,3,'inferred exterior fixture arm')
   m.tube(w3(c+.22*n,base+3.08),w3(c+.22*n,base+2.93),.09,9,'inferred warm downlight shade',r2=.16)
# Circular dark gable vents are directly visible source features. Exact station
# not registered; choose the long southern end plane where both pitches visible.
# Candidate vent on two roof ridge end walls, search local row at ridge.
for x0 in knots[[1,3]]:
 intersections=[]
 for A,B in zip(local,np.roll(local,-1,axis=0)):
  if (A[0]<=x0<B[0])or(B[0]<=x0<A[0]):
   f=(x0-A[0])/(B[0]-A[0]);intersections.append(A[1]+f*(B[1]-A[1]))
 if intersections:
  z=max(intersections);pt=glob([x0,z]);hh=eave+.88
  m.tube(w3(pt+.015*v,hh),w3(pt+.095*v,hh),.29,8,'source-observed circular gable vent',r2=.29)
  m.tube(w3(pt+.103*v,hh),w3(pt+.125*v,hh),.25,3,'dark vent grille',r2=.25)
stats=m.save(ROOT/'paulaner-mapped-single-storey-candidate.npz')
# Area equality proves roof pitch clipping follows mapped shell, not oversized
# added building. Plan ray clearance to mapped lower footway (not surveyed).
assert abs(sum(roofareas)-abs(area(raw)))<.005
q,_,_=way('40779310')
def nearest(p,q):return closest_path(p,q)[0]
mind=min(min(nearest(x,q)for x in raw),min(nearest(x,np.r_[raw,raw[:1]])for x in q))
# exact sampled boundary distance and public path check
s,pth=sample(q,.10)
dists=np.array([nearest(x,np.r_[raw,raw[:1]])for x in pth])
insideCount=sum(inside(x,raw)for x in pth)
insideMask=np.array([inside(x,raw)for x in pth]); insideStations=s[insideMask]; insideSpanM=float(insideStations.max()-insideStations.min())if insideStations.size else 0.
report=dict(status='unselected actual-named pavilion source-informed geometry; exterior candidate only',
 osmBuildingWay='160074088',osmVenueNode='784179440',venueNodeXZ=node.tolist(),venueNodeInsideExactMappedFootprint=True,
 exactFootprintXZ=raw.tolist(),mappedFootprintAreaM2=abs(area(raw)),pitchAreaSumM2=sum(roofareas),overtureBuildingID='54448026-5332-493a-9193-e89648add334',existingCNBHHeightM=23.464679718017578,
 candidateEaveHeightM=eave-base,candidateRoofPeakHeightM=peak-base,candidateBaseY=base,relativeGableShape='two pitch roofs ochre single-storey; estimated dimensions from human-scale gallery photo, not surveyed',materials=MAT,mesh=stats,nearRouteWay='40779310',routeSampleCount=len(pth),routeCenterlineInsideCandidateCount=int(insideCount),routeCenterlineInsideCandidateStationSpanM=insideSpanM,routeInsideMappedFootprintStationsM=insideStations.tolist(),minSampledFootprintClearanceM=float(dists.min()),mapVertexDistanceLowerBoundM=float(mind),
 sources=[
 {'url':'https://www.openstreetmap.org/node/784179440','license':'ODbL1.0, © OpenStreetMap contributors','claim':'Paulaner Münchner Biergarten POI is inside way160074088'},
 {'url':'https://www.openstreetmap.org/way/160074088','license':'ODbL1.0, © OpenStreetMap contributors','claim':'actual mapped pavilion exact footprint'},
 {'url':'https://www.bln-restaurants.com/paulaner/binjiang/','claim':'operator currently lists Paulaner Binjiang venue, large glass facade and terrace with 160+ seats'},
 {'url':'https://www.bln-restaurants.com/paulaner/binjiang/gallery/','specificReference':'gallery_paulaner-binjiang_01.jpg; gallery_paulaner-binjiang_09.jpg; gallery_paulaner-binjiang_12.jpg','claim':'operator visual factual reference single-storey ochre exterior, twin dark tiled roof slopes, white trim, circular high vents, tall rectangular dark-framed windows and wall lamps; no protected photo pixels or signage image acquired or embedded'},
 {'url':'https://www.smartshanghai.com/venue/236/Paulaner_Braeuhaus_%28Binjiang%29_shanghai','claim':'2026 Feb dated venue listing at 2967 Binjiang Ave near Huayuan Shiqiao Road corroborates same location'}
 ],
 limitations=['Pavilion shape/color cues from public operator gallery, not survey or a reusable licensed texture. Actual eave/ridge heights, facade bay divisions, ridge axis and wall lights approximate.','No logo or exact signage reproduction, no terrace boundary/seat placement invented, no public access or interior modeled.','Other connected mapped building way160074076 not proven part of Paulaner; leave original until independently identified.','Actual lower way40779310 has layer=-1 and unknown level; there is a mapped lower-level plan overlap with pavilion; actual floor or passage beneath structure and grade not verified. No Blender visual validation.'])
(ROOT/'paulaner-mapped-pavilion-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['materials','sources','exactFootprintXZ','limitations']},indent=2))
