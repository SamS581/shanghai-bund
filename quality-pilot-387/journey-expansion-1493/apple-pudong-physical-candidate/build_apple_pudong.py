"""Source-constrained Apple Pudong above-ground pavilion + sunken court.
Geometry only. No exterior photography copied into textures; no retail room.
Run python quality-pilot-387/journey-expansion-1493/apple-pudong-physical-candidate/build_apple_pudong.py
"""
from pathlib import Path
import json,math,argparse,xml.etree.ElementTree as ET,numpy as np
D=Path(__file__).resolve().parent; P=D.parent
ap=argparse.ArgumentParser();ap.add_argument('--plaza-depth',type=float,default=3.0);ap.add_argument('--historic-water',action='store_true');q=ap.parse_args()
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];G=json.load(open(P/'elevated-city-1506/city-mesh-1510-public.json'))['groundDatumY']
r=ET.parse(P/'map/pearl-context.osm').getroot();ns={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in r.findall('node')}
def way(i):
 w=r.find(f"way[@id='{i}']");a=np.array([ns[x.get('ref')]for x in w.findall('nd')]);a[:,0]=(a[:,0]-o['lon'])*o['metersPerDegLon'];a[:,1]=(o['lat']-a[:,1])*o['metersPerDegLat'];return a
p=way(255624910)[:-1];p2=way(166128036)[:-1];assert np.allclose(p,p2)
c0=p.mean(0);x=p-c0;coef=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],np.sum(x*x,axis=1),rcond=None)[0];C=c0+coef[:2];R=float(np.sqrt(coef[2]+np.dot(coef[:2],coef[:2])));res=np.linalg.norm(p-C,axis=1)-R
u=G-q.plaza_depth
V=[];F=[];M=[];Q=[];group=0
mats=[
 dict(name='clear low-iron curved glass',rgb=[.91,.95,.96],roughness=.035,metallic=0,transmission=1,ior=1.46,alpha=.13),
 dict(name='clear low-iron glass fin/roof beam',rgb=[.88,.95,.95],roughness=.06,metallic=0,transmission=1,ior=1.46,alpha=.24),
 dict(name='dark narrow glass seams',rgb=[.12,.16,.17],roughness=.32,metallic=.5),
 dict(name='brushed stainless-steel fittings and handrail',rgb=[.52,.55,.56],roughness=.27,metallic=.85),
 dict(name='light gray granite paving',rgb=[.49,.49,.47],roughness=.60,metallic=0),
 dict(name='granite joints',rgb=[.28,.28,.27],roughness=.75,metallic=0),
 dict(name='fritted translucent stair treads',rgb=[.65,.77,.78],roughness=.39,metallic=0,transmission=.45,alpha=.78,ior=1.46),
 dict(name='gray concrete retaining wall',rgb=[.55,.55,.53],roughness=.72,metallic=0),
 dict(name='subsurface dark depth boundary',rgb=[.035,.045,.05],roughness=.86,metallic=0),
 dict(name='warm-white suspended luminous signage',rgb=[.98,.98,.96],roughness=.28,metallic=0,emission=[2.4,2.4,2.25]),
 dict(name='gray stone tree planter',rgb=[.61,.60,.56],roughness=.7,metallic=0),
 dict(name='soil',rgb=[.16,.12,.09],roughness=.90,metallic=0),
 dict(name='tree bark',rgb=[.23,.16,.11],roughness=.87,metallic=0),
 dict(name='vegetation',rgb=[.13,.24,.09],roughness=.85,metallic=0),
 dict(name='historical reflecting pool optional',rgb=[.12,.20,.21],roughness=.12,metallic=0,transmission=.85,ior=1.333,alpha=.7)]
def xyz(x,y,z):return np.array([C[0]+x,u+y,C[1]+z])
def polar(r,t,h):return xyz(r*np.cos(t),h,r*np.sin(t))
def add(v,f,m):
 k=len(V);V.extend(v)
 for a in f:
  for j in range(1,len(a)-1):F.append((k+a[0],k+a[j],k+a[j+1]));M.append(m);Q.append(group)
def quad(v,m):add(v,[(0,1,2,3)],m)
def box(c,u0,v,w,m):
 c,u0,v,w=map(np.asarray,(c,u0,v,w));p=[c+i*u0+j*v+k*w for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(p,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def tube(a,b,r,m,n=8):
 a,b=np.asarray(a),np.asarray(b);d=b-a;d/=np.linalg.norm(d);v=np.cross(d,[1.,0,0] if abs(d[0])<.8 else [0,1.,0]);v/=np.linalg.norm(v);w=np.cross(d,v);t=np.arange(n)*2*np.pi/n;ring=r*(np.cos(t)[:,None]*v+np.sin(t)[:,None]*w)
 add(np.r_[a+ring,b+ring],[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]+[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))],m)
def arc(r,t0,t1,h,m,thick=.012,N=8):
 for a,b in zip(np.linspace(t0,t1,N+1)[:-1],np.linspace(t0,t1,N+1)[1:]):tube(polar(r,a,h),polar(r,b,h),thick,m)
def panel(r,t0,t1,h0,h1,m):
 quad([polar(r,t0,h0),polar(r,t1,h0),polar(r,t1,h1),polar(r,t0,h1)],m)
def ann(ri,ro,t0,t1,h,m):
 quad([polar(ri,t0,h),polar(ro,t0,h),polar(ro,t1,h),polar(ri,t1,h)],m)
def cylinder(x,z,h0,h1,r,m,n=24):
 a=xyz(x,h0,z);b=xyz(x,h1,z);tube(a,b,r,m,n)
# Engineer 5m radius/13m tall. Manufacturer 12 curved panels 12.8m.
# 2025 image roof/double beam, narrow seams. In photo entrance faces roughly NW.
outer=5.;H=13.;door_h=3.1;door_phi=math.radians(225)
group=0
for i in range(12):
 a=door_phi-math.pi/12+i*math.pi/6;b=a+math.pi/6
 for j in range(12):
  t0=a+(b-a)*j/12;t1=a+(b-a)*(j+1)/12
  # One doorway bay; closed frameless transparent doors in base. Upper main panel
  # represented separately from door threshold. Orientation provisional.
  panel(outer,t0,t1,.1 if i!=0 else door_h,12.9,0)
  if i==0:panel(outer,t0,t1,.1,door_h,0)
  ann(1.55,outer,t0,t1,12.95,0);ann(.06,1.55,t0,t1,12.95,0)
  arc(outer,t0,t1,.09,3,.025,N=1);arc(outer,t0,t1,12.95,2,.025,N=1)
  arc(1.55,t0,t1,12.93,2,.018,N=1)
 tube(polar(outer,a,.1),polar(outer,a,12.9),.010,2)
 # full-height narrow radial glass fin, virtually invisible except edges
 quad([polar(4.65,a,.1),polar(4.99,a,.1),polar(4.99,a,12.9),polar(4.65,a,12.9)],1)
 box((polar(1.55,a,12.86)+polar(5,a,12.86))/2,
   (polar(5,a,12.86)-polar(1.55,a,12.86))/2,[0,.09,0],[-.013*np.sin(a),0,.013*np.cos(a)],1)
 for h in [.31,4.2,8.35,12.7]:
  tube(polar(4.65,a,h),polar(5.,a,h),.026,3)
# curved door leaves split at midpoint w discreet horizontal and vertical hardware.
arc(5,door_phi-math.pi/12,door_phi+math.pi/12,door_h,3,.024)
tube(polar(5,door_phi,.1),polar(5,door_phi,door_h),.018,2)
for s in [-1,1]:
 t=door_phi+s*.027;tube(polar(5.07,t,1.15),polar(5.07,t,1.85),.017,3)
# Small suspended canopy visible over doorway, not a solid awning.
for j in range(12):
 a=door_phi-math.pi/12+j*math.pi/72;b=a+math.pi/72;ann(4.65,5.20,a,b,door_h+.08,1)
# No exact logo vector; recognizable generic original silhouette constructed from
# smooth outline (brand only used to identify the physical landmark).
# It hangs centrally below roof, planar oriented toward main public court.
t=np.array([-np.sin(door_phi),0,np.cos(door_phi)])
d=np.array([np.cos(door_phi),0,np.sin(door_phi)])
anchor=xyz(0,9.15,0)+d*.65
# explicit outline defines apple body incl. bite (inspired by real public signage, not extracted).
outline=np.array([[-.0,.58],[-.34,.69],[-.63,.62],[-.79,.40],[-.84,.08],[-.72,-.28],[-.50,-.60],[-.33,-.68],[-.14,-.60],[.04,-.57],[.25,-.67],[.43,-.62],[.63,-.36],[.75,-.06],[.51,.10],[.46,.29],[.55,.44],[.66,.49],[.46,.63],[.19,.67]])
# triangulate via ear clipping rather than fan to avoid bite bridging.
def earclip(a):
 def cross2(x,y):return x[0]*y[1]-x[1]*y[0]
 if np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))<0:a=a[::-1]
 ids=list(range(len(a)));f=[]
 while len(ids)>3:
  done=False
  for k in range(len(ids)):
   i,j,l=ids[k-1],ids[k],ids[(k+1)%len(ids)];A,B,C0=a[[i,j,l]]
   if cross2(B-A,C0-A)<=0:continue
   if any(min(cross2(B-A,a[z]-A),cross2(C0-B,a[z]-B),cross2(A-C0,a[z]-C0))>=-1e-10 for z in ids if z not in (i,j,l)):continue
   f.append((i,j,l));ids.pop(k);done=True;break
  if not done:raise RuntimeError('outline')
 f.append(tuple(ids));return a,f
a,f=earclip(outline);add([anchor+t*x*1.55+[0,y*1.55,0] for x,y in a],f,9)
leaf=np.array([[0.07,.72],[.16,1.02],[.36,1.18],[.47,1.20],[.46,.99],[.27,.79]])
a,f=earclip(leaf);add([anchor+t*x*1.45+[0,y*1.45,0] for x,y in a],f,9)
tube(anchor+[0,1.7,0],xyz(0,12.90,0),.009,3)
# Source published 6.25m staircase OD, 1.70m width, 4.9m descent, 32 treads.
# No shop interior; glass stair is visual-only below threshold with dark lower cutoff.
group=1;sr=3.125;ir=sr-1.70;rise=4.9/32
def stairs(t0,span):
 for i in range(32):
  a=t0+span*i/32;b=t0+span*(i+1)/32;h=-(i+1)*rise
  for j in range(4):
   aa=a+(b-a)*j/4;bb=a+(b-a)*(j+1)/4;ann(ir,sr,aa,bb,h,6);panel(sr,aa,bb,h-.06,h,6)
   quad([polar(sr,aa,h),polar(sr,bb,h-rise/4),polar(sr,bb,h+1.06-rise/4),polar(sr,aa,h+1.06)],1)
   tube(polar(sr,aa,h+1.06),polar(sr,bb,h+1.06-rise/4),.028,3)
 for j in range(96):
  a=t0+j*2*np.pi/96;b=a+2*np.pi/96
  panel(ir,a,b,-4.9,.02,1)
stairs(door_phi,2*np.pi*1.18)
# Floor threshold ring, below-grade view terminates on concealed dark disk.
for i in range(144):
 a=i*2*np.pi/144;b=a+2*np.pi/144;ann(sr,5,a,b,0,4)
 # Retail cut-off surface intentionally dark—not reconstructed retail floor.
 ann(.03,4.97,a,b,-4.91,8)
# Sunken circular public court; its mapped area bounds derive from 166128036.
# Retaining wall omitted around observed/map northwest entrance.
group=2;N=192;tt=np.arange(N+1)*2*np.pi/N
entrance=math.atan2(*(way(166128038)[-1]-C)[::-1])
def delta(a,b):return (a-b+np.pi)%(2*np.pi)-np.pi
# exact concentric paving ring and subtle joints; width/pitch are visually inferred.
for i,(a,b) in enumerate(zip(tt[:-1],tt[1:])):
 ann(5,R,a,b,.0,4)
 if abs(delta((a+b)/2,entrance))>math.radians(28):
  panel(R,a,b,0,q.plaza_depth,7)
  panel(R,a,b,q.plaza_depth,q.plaza_depth+1.10,1)
  arc(R,a,b,q.plaza_depth+1.10,3,.025,1)
  if i%4==0:tube(polar(R,a,q.plaza_depth),polar(R,a,q.plaza_depth+1.10),.022,3)
 if i%4==0:tube(polar(5,a,.007),polar(R,a,.007),.009,5)
 for rr in np.arange(6.2,R,1.08):arc(rr,a,b,.008,5,.006,1)
 if q.historic_water and abs(delta((a+b)/2,door_phi))>math.radians(29):ann(5.05,8.0,a,b,.018,14)
# mapped public step leg: sloped direction from plaza perimeter to ring footway.
# Width and height are provisional; geometric step run uses mapped endpoints.
st=way(166128038)-C;d=st[1]-st[0];L=float(np.linalg.norm(d));d/=L;e=np.array([-d[1],d[0]])
ns0=round(q.plaza_depth/.16);dd=L/ns0;st_width=4.0
for i in range(ns0):
 xz=st[0]+d*(i+.5)*dd;h=(i+1)*q.plaza_depth/ns0
 box(xyz(xz[0],h-.14,xz[1]),[d[0]*dd/2,0,d[1]*dd/2],[0,.14,0],[e[0]*st_width/2,0,e[1]*st_width/2],4)
# two visually observed round stone planters at left/right of entry; uncertain positions
group=3
for ang in [door_phi-.86,door_phi+.86]:
 xz=np.array([np.cos(ang),np.sin(ang)])*10.7
 cylinder(*xz,0,.32,1.45,10);cylinder(*xz,.32,.35,1.29,11)
 tube(xyz(xz[0],.35,xz[1]),xyz(xz[0],3.5,xz[1]),.13,12,n=12)
 # simple coherent foliage geometry not photo scan. Separate group optional.
 rng=np.random.default_rng(105)
 for j in range(36):
  a=rng.uniform(0,np.pi*2);rr=rng.uniform(.3,2.0);h=rng.uniform(3.0,5.4);pt=xyz(xz[0]+rr*np.cos(a),h,xz[1]+rr*np.sin(a));r0=rng.uniform(.36,.72)
  # octahedra avoid alpha texture.
  add([pt+[r0,0,0],pt+[-r0,0,0],pt+[0,r0,0],pt+[0,-r0,0],pt+[0,0,r0],pt+[0,0,-r0]],[(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)],13)
v=np.asarray(V,'f4');f=np.asarray(F,'i4');m=np.asarray(M,'i2');qg=np.asarray(Q,'i2');A=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
assert np.isfinite(v).all() and A.min()>1e-7
# radius/height test on source envelope geometry, pin top/bottom bound excluding canopy.
assert abs(outer-5)<1e-10 and H==13 and abs(12.9-.1-12.8)<1e-10
assert len(p)==27 and np.max(np.abs(res))<.4
np.savez_compressed(D/'apple-pudong-mesh.npz',vertices=v,triangles=f,material_ids=m,group_ids=qg)
audit=dict(status='standalone physical exterior candidate, not surveyed or validated in integrated renderer',coordinateFrame='existing x east/y up/z south',
centerXZ=C.tolist(),sourceCircleRadiusM=R,circleFitRMSEM=float(np.sqrt(np.mean(res**2))),circleFitMaxM=float(np.max(np.abs(res))),sourceShapeWay='255624910',
legacyObjectToExclude={'osmWay':'255624910','reason':'location=underground, layer=-2, level=-2; way coincides exactly with pedestrian area 166128036, not 10m glass pavilion'},
terrainCutRequired={'courtPolygonXZ':p.tolist(),'stepEndpointsXZ':way(166128038).tolist(),'stepWidthEstimatedM':st_width,'reason':'remove/clip legacy grade within polygon for the sunken court and below-grade stairs; preserve outside sidewalks; do not delete surrounding terrain indiscriminately'},
gradeAssumedY=G,plazaAssumedDepthM=q.plaza_depth,plazaFloorY=u,pavilionTopNominalY=u+H,
pavilion={'radiusM':5,'heightM':13,'paneCount':12,'panelHeightM':12.8,'panelSegmentDeg':30,'internalFullHeightFins':12,'entranceAzimuthApproxDegFromEastTowardSouth':225},
spiral={'outerDiameterM':6.25,'widthM':1.70,'innerRadiusM':ir,'descentM':4.9,'treads':32,'riseM':rise,'turnEstimate':1.18,'note':'visible staircase approximation only; underground retail not built or represented as accessible'},
plazaSteps={'mapWay':166128038,'estimatedWidthM':st_width,'mappedLengthM':L,'estimatedTreads':ns0},
groups={'0':'pavilion, glass and suspended original approximated public signage','1':'pavilion threshold and visible descent only','2':'sunken court/estimated step access','3':'optional approximate planter tree geometry'},
materials=mats,counts={'vertices':int(len(v)),'triangles':int(len(f)),'minTriangleDoubleAreaM2':float(A.min()),'perGroupTriangles':{str(i):int(np.sum(qg==i))for i in range(4)}},
historicalWaterEnabled=bool(q.historic_water),references=[
 {'url':'https://www.eocengineers.com/projects/apple-pudong-109/','supports':'13m total; radius5; one-piece curved glass shell and full-height internal fins; radial beam roof and central glass drum'},
 {'url':'https://automation.northglass.global/a/company-news/eglass.html','supports':'12 curved glass panels 12.8m; maker report 2025'},
 {'url':'https://www.dbz.de/artikel/dbz_Makellose_Glashuelle_Apple_Flagship_Store_in_Shanghai_CN-1982740.html','supports':'32 fritted treads, 4.9m descent, 6.25m OD, 1.7m width; historic 3m reflecting pool absent in entrance segments; dimensions vary slightly by source, prefer engineer/maker for tower envelope'},
 {'url':'https://commons.wikimedia.org/wiki/File:Apple_Store_Pudong_20251126.jpg','author':'Supanut Arunoprayote','license':'CC BY 4.0','supports':'current glazing, joints, stone and trees; no pixels embedded'},
 {'url':'https://commons.wikimedia.org/wiki/File:Apple_Store_Pudong_20251126_(II).jpg','author':'Supanut Arunoprayote','license':'CC BY 4.0','supports':'same current façade, narrow joints, store insignia'},
 {'url':'https://commons.wikimedia.org/wiki/File:Shanghai_IFC_and_Apple_Store_Pudong_20251126.jpg','author':'Supanut Arunoprayote','license':'CC BY 4.0','supports':'sunken circular court, curved retaining wall with glass parapet, plaza vegetation'},
 {'url':'https://www.openstreetmap.org/way/166128036','license':'ODbL 1.0','supports':'mapped plaza footprint, identical to underground store polygon; center fit not survey'}],
limitations=['Current water presence unconfirmed; default no pool because 2025 photos front public access paved, optional historical configuration explicitly separate.',
 'Grade, plaza depth, entrance exact azimuth, external step width/count and stair turn inferred; source dimensions only where identified.',
 'Logo outline manually approximated for landmark identification; no logo file copied. Current decorative stickers not reproduced.',
 'No underground retail room, no claim accessible stairs, no integrated render. Actual collision/terrain cut must be applied by downstream renderer.',
 'Clear glass requires transmission/refraction rather than opaque face material. Alpha field is fallback only.'])
(D/'apple-pudong-public.json').write_text(json.dumps(audit,indent=2))
print({k:audit[k]for k in ['centerXZ','sourceCircleRadiusM','circleFitRMSEM','circleFitMaxM','plazaFloorY','pavilionTopNominalY','counts']})
