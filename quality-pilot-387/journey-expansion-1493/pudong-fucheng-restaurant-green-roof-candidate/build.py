"""OSM restaurant row with elevated footways over mapped structure.
Exact multipolygon and hole, source 2026 Sentinel broad cover, nominal low
partly-buried rooftop hypothesis (not measured or verified accessible).
No source photo pixels/signage, no shared scene edit.
"""
from pathlib import Path
import numpy as np,json,math
from scipy.spatial import Delaunay
from PIL import Image
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;BR=P/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
sv=__file__;__file__=str(BR/'build.py');exec(compile(src,'map_mesh_defs','exec'));__file__=sv;ROOT=Path(__file__).resolve().parent;P=ROOT.parent
MAT=[
 dict(name='neutral gray stone retaining wall inferred',rgb=[.43,.43,.40],roughness=.87),
 dict(name='broad Sentinel-classified vegetation roof cover',rgb=[.145,.255,.066],roughness=.95),
 dict(name='unknown nonvegetated roof neutral paving hypothesis',rgb=[.46,.455,.42],roughness=.91),
 dict(name='dark base below adjacent grade',rgb=[.27,.28,.25],roughness=.93),
 dict(name='pale stone roof edge trim inferred',rgb=[.58,.57,.51],roughness=.82),
 dict(name='dark warm storefront frame inferred',rgb=[.10,.09,.07],roughness=.42,metallic=.25),
 dict(name='cool gray storefront glass inferred',rgb=[.12,.19,.18],roughness=.19,metallic=.35),
 dict(name='warm neutral storefront glazing variation',rgb=[.19,.22,.17],roughness=.24,metallic=.28),
]
outer,_,_=way('448072315');hole,_,_=way('448072316');outer=outer[:-1];hole=hole[:-1]
def area(p):return .5*abs(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))
def inside(q,p):
 q=np.asarray(q);x=q[...,0,None];z=q[...,1,None];xx=p[:,0];zz=p[:,1];return np.sum(((zz>z)!=(np.roll(zz,-1)>z))&(x<(np.roll(xx,-1)-xx)*(z-zz)/(np.roll(zz,-1)-zz+1e-15)+xx),axis=-1)%2>0
def near(q,p):
 p=np.r_[p,p[:1]];e=np.diff(p,axis=0);d=q[:,None]-p[:-1];u=np.clip(np.sum(d*e,axis=-1)/np.maximum(np.sum(e*e,axis=-1),1e-10),0,1);return np.linalg.norm(d-u[:,:,None]*e,axis=2).min(1)
# Strong map relation: exact park boundary, tenant points and high layer paths.
park=way('40779292')[0][:-1];assert inside(outer,park).all()
poiids=['4451234431','4451359095','8474294612','13123512703']
pois=[]
for i in poiids:
 node=R.find("node[@id='%s']"%i);t={x.get('k'):x.get('v')for x in node.findall('tag')}
 q=N[i];assert inside(q,outer) and not inside(q,hole)
 pois.append(dict(nodeId=i,xz=q.tolist(),tags=t))
roof_paths=[]
for id0 in ['160074069','448072318','448072320','448072322','448072323']:
 p,n,t=way(id0);s,q=sample(p,.2);m=inside(q,outer)&~inside(q,hole);roof_paths.append(dict(wayId=id0,tags=t,sampledPlanInFootprintCount=int(m.sum()),lengthM=float(s[-1]),approxPlanInsideLengthM=float(np.sum(np.diff(s)*(.5*m[:-1].astype(float)+.5*m[1:].astype(float)))),mappedXZ=p.tolist()))
assert all(x['tags'].get('layer')=='1'for x in roof_paths)
# Raw Sentinel vegetation classification (land-support mask excludes mapped roofs
# by design, so do not conflate it with independently sourced SCL pixel classes).
E=P/'elevated-city-1506';sm=json.load(open(E/'sentinel-1507-public.json'));scl=np.array(Image.open(E/'sentinel-city-scl-1507.png'));H,W=scl.shape;xmin,ymin,xmax,ymax=sm['boundsWGS84']
def pix(q):
 q=np.asarray(q);lon=O['lon']+q[...,0]/O['metersPerDegLon'];lat=O['lat']-q[...,1]/O['metersPerDegLat'];return np.stack([np.floor((lon-xmin)/(xmax-xmin)*W).astype(int),np.floor((ymax-lat)/(ymax-ymin)*H).astype(int)],axis=-1)
xy=np.array(np.meshgrid(np.arange(outer[:,0].min(),outer[:,0].max(),1),np.arange(outer[:,1].min(),outer[:,1].max(),1))).reshape(2,-1).T;g=xy[inside(xy,outer)&~inside(xy,hole)];p0=pix(g);cl=scl[p0[:,1],p0[:,0]]
# Exact conforming triangulated ring; tessellation only color tiling, not
# higher resolution source detail. Boundary area must match original map.
step=1.5
def dense(p):
 q=[]
 for a,b in zip(p,np.roll(p,-1,axis=0)):
  n=int(np.ceil(np.linalg.norm(b-a)/step));q.extend(a+(b-a)*np.arange(n)[:,None]/n)
 return np.array(q)
oo=dense(outer);hh=dense(hole)
xy=np.array(np.meshgrid(np.arange(outer[:,0].min(),outer[:,0].max(),step),np.arange(outer[:,1].min(),outer[:,1].max(),step))).reshape(2,-1).T
g=xy[inside(xy,outer)&~inside(xy,hole)];g=g[(near(g,outer)>step*.40)&(near(g,hole)>step*.40)]
pts=np.r_[oo,hh,g];f=Delaunay(pts).simplices;c=pts[f].mean(1);f=f[inside(c,outer)&~inside(c,hole)]
areaRef=area(outer)-area(hole);areaNew=sum(area(pts[a])for a in f);assert abs(areaRef-areaNew)<.001,(areaRef,areaNew)
# Ensure oriented CCW in horizontal XZ; derive true outer/hole boundary from
# surviving triangles and verify all boundary segments lie on source ring.
v=pts[f];u0=v[:,1]-v[:,0];u1=v[:,2]-v[:,0];a2=u0[:,0]*u1[:,1]-u0[:,1]*u1[:,0];f=f[np.abs(a2)>1e-8];a2=a2[np.abs(a2)>1e-8];f[a2<0]=f[a2<0,::-1]
edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);key=np.sort(edges,axis=1);_,inv,count=np.unique(key,axis=0,return_inverse=True,return_counts=True);bd=edges[count[inv]==1];mid=pts[bd].mean(1);assert np.max(np.minimum(near(mid,outer),near(mid,hole)))<1e-5
# Remove unused collinear Delaunay points; important for exact topology/roof
# cover geometry. Use low semi-buried body, roof match earlier upper route
# nominal 6.9m design-datum hypothesis only; no measured building grade.
used=np.unique(f.ravel());remap=np.full(len(pts),-1,int);remap[used]=np.arange(len(used));pts=pts[used];f=remap[f];bd=remap[bd]
roof=BASE-4.54+6.9;base=roof-3.85;n=len(pts)
tri=pts[f];center=tri.mean(1);pp=pix(center);cclass=scl[pp[:,1],pp[:,0]]
# assign top vegetation if source SCL=4 only; neutral stone for other classes
top_m=np.where(cclass==4,1,2).tolist()
V=np.array([[x,y,z]for y in [base,roof]for x,z in pts])
fs=[tuple(x)for x in f]+[tuple((x+n)[::-1])for x in f]+[(b,a,a+n,b+n)for a,b in bd]
m=Mesh();m.add(V,fs,[3]*len(f)+top_m+[0]*len(bd),'source mapped exact outer+inner low roof shell')
stats=m.save(ROOT/'fucheng-exact-low-roof-shell-unselected.npz')
areaByMat={k:sum(area(t)for t,mi in zip(tri,top_m)if mi==k)for k in [1,2]}
# Optional side facade only toward mapped Fucheng road and directly associated
# restaurant POI edge segments. No exact storefront layout, no signage or doors.
road=np.r_[way('10639405')[0],way('1211164737')[0][1:]]
fac=Mesh();rng=np.random.default_rng(6651434);facEdges=[]
# signed orientation CCW outer
p=outer.copy();sign=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
if sign<0:p=p[::-1]
for j,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 d=b-a;L=float(np.linalg.norm(d));d/=L;n0=np.array([d[1],-d[0]]);c=.5*(a+b)
 ds,i,ff,_=closest_path(c,road);rc=road[i]+ff*(road[i+1]-road[i]);direction=rc-c;direction/=np.linalg.norm(direction)
 if n0@direction<.4 or ds>65:continue
 # Keep long road-facing restaurant edge near actual venue POI nodes.
 if min(np.linalg.norm(np.array(z['xz'])-c)for z in pois)>42:continue
 facEdges.append(dict(outerEdgeIndex=j,lengthM=L,roadDistanceM=ds,xz=[a.tolist(),b.tolist()]))
 bays=max(1,round(L/2.8));width=L/bays
 def panel(s0,s1,h0,h1,near,far,mat,label):
  cc=a+(s0+s1)*d/2+(near+far)*n0/2
  fac.box(w3(cc,base+(h0+h1)/2),w3(d*(s1-s0)/2,0),np.array([0,(h1-h0)/2,0]),w3(n0*(far-near)/2,0),mat,label)
 panel(0,L,3.45,3.84,.00,.085,4,'inferred pale stone roof edge band')
 for k in range(bays):
  l=k*width+.12;r=(k+1)*width-.12
  panel(l,r,.48,3.24,.018,.06,int(rng.choice([6,7],p=[.70,.30])),'inferred single-storey restaurant glazing')
  panel(l-.035,l+.03,.45,3.3,.055,.11,5,'dark storefront frame')
  panel(r-.03,r+.035,.45,3.3,.055,.11,5,'dark storefront frame')
  panel(l,r,3.19,3.26,.055,.11,5,'top transom')
  panel(l,r,.49,.55,.055,.11,5,'lower sill')
  panel((l+r)/2-.026,(l+r)/2+.026,.55,3.19,.055,.10,5,'inferred central mullion')
facstats=fac.save(ROOT/'optional-road-facing-restaurant-frontage-unselected.npz')if facEdges else None
# Actual 1620 view projection of obsolete tall object versus candidate low roof.
route=np.load(P/'pudong-paulaner-public-bypass-candidate/upper-291m-greenway-rounded-centerline.npz')['xz'];C0=route[40];dv=route[60]-C0;f0=np.r_[dv[0],-.12*np.linalg.norm(dv),dv[1]];f0/=np.linalg.norm(f0);rt=np.cross(f0,[0,1,0]);rt/=np.linalg.norm(rt);up=np.cross(rt,f0)
def projection(yy):
 V0=np.array([[x,y,z]for y in yy for x,z in outer])-np.r_[C0[0],.58,C0[1]];den=V0@f0;ok=den>.1;xx=384+(23*768/36)*(V0[ok]@rt)/den[ok];y=216-(23*768/36)*(V0[ok]@up)/den[ok];return [float(xx.min()),float(y.min()),float(xx.max()),float(y.max())]
# Check actual candidate model plan does not occupy upper pathway; nearest
# route edge remains as before; potential layer1 roof paths are not joined.
insideRoute=inside(route,outer)&~inside(route,hole)
assert not insideRoute.any()
out=dict(status='unselected evidence-guided semi-buried green roof/restaurant row hypothesis; exact plan and cover evidence, real height unknown',
 osmRelation='6651434',outerWay='448072315',innerWay='448072316',exactOuterXZ=outer.tolist(),exactInnerHoleXZ=hole.tolist(),exactFootprintAreaM2=areaRef,meshTriangulatedPlanAreaM2=areaNew,sourceParkRelation='12980921',sourceParkOuterWay='40779292',entireOuterBoundaryInsidePark=True,tenantNodes=pois,elevatedLayer1Footways=roof_paths,
 overtureBuildingID='f238526b-f0f0-4a00-a744-0cac9fbd5a72',existingCNBHHeightM=19.990732192993164,candidateNominalBodyHeightM=3.85,candidateRoofY=roof,candidateBaseY=base,roofLevelHypothesis='same nominal 6.9m relative design datum as adjacent candidate upper route; actual local roof and Fucheng road level not surveyed',
 materials=MAT,mesh=stats,sourceVegetation=dict(sourceItemId=sm['sourceItemId'],sourceDateUTC=sm['sourceDateUTC'],license=sm['license'],attribution=sm['attribution'],rawSCL1mAreaSampleCount=len(cl),vegetationSamples=int((cl==4).sum()),vegetationFraction=float((cl==4).mean()),sourceUniquePixels=len(set(map(tuple,p0.tolist()))),roofTiledVegetationAreaM2=areaByMat[1],roofTiledNeutralAreaM2=areaByMat[2],limits='Original 10m SCL class4, ground vegetation vs green roof vs tree canopy not distinguishable. 1m sampling estimates area coverage only, 1.5m mesh tessellation not new source detail.'),optionalEstimatedRoadFacade=dict(mesh=facstats,edges=facEdges,limits='Road frontage confirmed venue row, exact window bays are explicitly visual hypotheses. No logo, door access or tenant unit layout claimed.'),actual1620CameraOldApproxProjectedBoundsPx=projection([BASE,BASE+19.9907]),actual1620CameraCandidateProjectedBoundsPx=projection([base,roof]),upperRoutePlanSamples=len(route),upperRouteInsideFootprintSamples=int(insideRoute.sum()),
 sources=[
 {'url':'https://www.openstreetmap.org/relation/6651434','license':'ODbL1.0 © OpenStreetMap contributors','claim':'exact mapped building multipolygon and courtyard hole'},
 {'url':'https://www.openstreetmap.org/relation/12980921','license':'ODbL1.0 © OpenStreetMap contributors','claim':'named Binjiang Park fully encloses outer building relation'},
 {'url':'https://www.caapai.com/ljz-pic/','claim':'2019 China Academy of Art site reference describes Fudu riverside Happy Square as semi-underground structural space; photographs show broad low landscaped grounds, no building-specific survey'},
 {'url':'https://www.shobserver.cn/wxShare/html/234012.htm','claim':'primary original developer describes green waterfront public park, natural paving and wide sloped landscape'},
 {'url':'https://www.poetshg.com/brownstone.html','claim':'primary Brownstone Fucheng location section: 28 Fucheng Road, source operator map shows row in multilevel green landscape. No image reused.'},
 {'url':'https://english.shanghai.gov.cn/en-MidEastTaste-travelinshanghai/20240726/ee791139e3ba4388b2adc414458282ff.html','claim':'municipal tourism guide Eli Falafel 24 Fucheng Road confirms actual establishment adjacent mixed restaurant row'},
 {'url':'https://www.meet-in-shanghai.net/en/news/new-pedestrian-streets-to-open-in-lujiazui-915751/','claim':'official tourism website confirms restaurant/bar row on Fucheng Road including Fat Cow, Eli Falafel and Roof P.M; public events separate from permanent access'}
 ],
 limitations=['No survey of relation height/roof contour. 3.85m low shell is a testable hypothesis based on venue function, raised paths crossing footprint and actual vegetation classification, not authoritative building height.','Exact individual tenant units, retaining edges, roof access, courtyard condition and Fucheng street grade unverified. Do not claim this is a playable roof or restaurant interior.','Source raw 10m vegetation evidence does not locate individual trees; no invented tree geometry or private access. No photos or signage embedded. No actual render yet.'])
(ROOT/'fucheng-restaurant-green-roof-public.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k in ['status','exactFootprintAreaM2','mesh','sourceVegetation','optionalEstimatedRoadFacade','actual1620CameraOldApproxProjectedBoundsPx','actual1620CameraCandidateProjectedBoundsPx','elevatedLayer1Footways']},indent=2))
