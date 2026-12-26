"""Mapped local path and separately photo-constrained 2024 Greenway candidate.
No photographic texture embedded. Coordinates x east, y up, z south.
Run with numpy only. Distinct NPZ files prevent accidental double rendering.
"""
from pathlib import Path
import json, math,xml.etree.ElementTree as ET,numpy as np
D=Path(__file__).resolve().parent;P=D.parent
O=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84']; lon,lat=121.498147,31.233203
S=np.array([O['metersPerDegLon'],-O['metersPerDegLat']]);C=(np.array([lon,lat])-[O['lon'],O['lat']])*S
R=ET.parse(P/'map/journey-corridor.osm').getroot();nodes={n.get('id'):(float(n.get('lon')),float(n.get('lat'))) for n in R.findall('node')}
def local(id):
 w=R.find(f"way[@id='{id}']");return (np.array([nodes[n.get('ref')]for n in w.findall('nd')])-[lon,lat])*S
cycle=local('1167918418');foot=local('964420082');bank=local('71118583')
base=json.load(open(P/'elevated-city-1506/city-mesh-1510-public.json'))['groundDatumY']; Y=base+4.0 # layer 1 bridge, 4m unmeasured assumption
heading=253.90576171875;pitch=math.radians(2);h=math.radians(heading)
Fwd=np.array([math.sin(h),-math.cos(h)]);Right=np.array([math.cos(h),math.sin(h)])
# 28mm-equivalent horizontal FOV prior. Cropped 16:9 image; principal point/pitch assumed.
fx=28/36; aspect=4032/2268; eye=1.65
def G(u,v):
 dx=(u-.5)/fx; dy=-(v-.5)/(fx*aspect)
 vert=math.sin(pitch)+dy*math.cos(pitch);forward=math.cos(pitch)-dy*math.sin(pitch)
 assert vert<-.015
 return eye/(-vert)*(Right*dx+Fwd*forward)
def world(a,z=0): return [float(C[0]+a[0]),float(Y+z),float(C[1]+a[1])]
Mats=[dict(name='muted red resin/asphalt',rgb=[.29,.21,.20],roughness=.93),dict(name='light warm-gray paving',rgb=[.63,.61,.57],roughness=.87),dict(name='soil',rgb=[.20,.135,.08],roughness=.95),dict(name='lawn base',rgb=[.11,.20,.045],roughness=.96),dict(name='grass blades',rgb=[.17,.31,.055],roughness=.94),dict(name='pale ivory-green metal fins',rgb=[.72,.76,.56],roughness=.55,metallic=.1),dict(name='reddish timber handrail',rgb=[.35,.13,.09],roughness=.63),dict(name='dark gray granite planter edges',rgb=[.30,.31,.30],roughness=.8),dict(name='dark low bollards',rgb=[.06,.063,.06],roughness=.5,metallic=.6),dict(name='dark rope',rgb=[.12,.15,.16],roughness=.93),dict(name='dark gray pebble / drainage transition',rgb=[.20,.22,.20],roughness=.95),dict(name='cream signage support',rgb=[.61,.61,.51],roughness=.7),dict(name='mapped generic footway',rgb=[.45,.44,.41],roughness=.95)]
class Mesh:
 def __init__(self):self.V=[];self.F=[];self.M=[]
 def add(self,v,f,m):
  k=len(self.V);self.V.extend(v)
  for face in f:
   for j in range(1,len(face)-1):self.F.append((k+face[0],k+face[j],k+face[j+1]));self.M.append(m)
 def quad(self,v,m):self.add(v,[(0,1,2,3)],m)
 def ribbon(self,a,b,h,m):
  for i in range(len(a)-1):self.quad([world(a[i],h),world(b[i],h),world(b[i+1],h),world(a[i+1],h)],m)
 def box(self,c,u,v,w,m):
  c,u,v,w=map(np.array,(c,u,v,w));a=[(c+i*u+j*v+k*w).tolist()for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
  self.add(a,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
 def segment(self,a,b,h,w,d,m):
  a,b=np.array(a),np.array(b);u=(b-a)/2;n=np.array([-u[1],u[0]])/np.linalg.norm(u)
  self.box(world((a+b)/2,h),[u[0],0,u[1]],[0,w/2,0],[n[0]*d/2,0,n[1]*d/2],m)
 def save(self,name):
  v=np.array(self.V,np.float32);f=np.array(self.F,np.int32);m=np.array(self.M,np.int16)
  normal=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);good=normal>1e-7
  np.savez_compressed(D/name,vertices=v,triangles=f[good],material_ids=m[good]);assert np.isfinite(v).all() and good.all()
  return dict(vertices=len(v),triangles=len(f),minDoubleArea=float(normal.min()))
def arc(p):return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
def resample(p,step=.3):
 s=arc(p);t=np.linspace(0,s[-1],math.ceil(s[-1]/step)+1)
 return np.column_stack([np.interp(t,s,p[:,i])for i in (0,1)])
def offset(p,width):
 tangent=np.gradient(p,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None];n=np.column_stack([-tangent[:,1],tangent[:,0]])
 return p+n*width,p-n*width
def closest(p,a):
 b=np.diff(a,axis=0);f=np.clip(np.sum((p-a[:-1])*b,axis=1)/np.sum(b*b,axis=1),0,1);q=a[:-1]+f[:,None]*b;i=np.argmin(np.linalg.norm(q-p,axis=1));return q[i],float(np.linalg.norm(q[i]-p)),float(arc(a)[i]+f[i]*np.linalg.norm(b[i]))
# Distinct mapped path candidates. Clip to local 75m cycle span and full footway.
qc,dc,sc=closest(np.zeros(2),cycle);s=arc(cycle);ts=np.linspace(max(0,sc-30),min(s[-1],sc+45),251);mc=np.column_stack([np.interp(ts,s,cycle[:,i])for i in (0,1)])
mf=resample(foot,0.3);mapm=Mesh();a,b=offset(mc,1.5);mapm.ribbon(a,b,0.0,0);a2,b2=offset(mf,1.5);mapm.ribbon(a2,b2,.005,12)
# DON'T render inferred bridge and image candidate simultaneously before registration.
map_stats=mapm.save('mapped-path-context.npz')
# Photo planar patch: camera-pose-constrained ground points manually annotated on photo,
# not multiview geometry. The near image corridor is sampled in horizontal rows.
rows=[(.985,.194,.442),(.9,.196,.387),(.82,.183,.327),(.75,.153,.267),(.70,.124,.215),(.65,.100,.175),(.62,.083,.149)]
L=np.array([G(a,v) for v,a,b in rows]);U=np.array([G(b,v)for v,a,b in rows]);mid=(L+U)/2
m=Mesh();m.ribbon(L,U,.012,0)
# Site base plane, behind camera a little for translated inspection, extending to y~0.59 image.
# No automatic extrapolation past ground-height hypothesis.
lo=-28;hi=28;front=45;back=-4
q=[Right*lo+Fwd*back,Right*hi+Fwd*back,Right*hi+Fwd*front,Right*lo+Fwd*front]
m.quad([world(x,-.012)for x in q],1)
# Near left greens separated by fence and thin drainage strip.
for a,b in [(L,np.array([G(max(.001,x-.10),v) for v,x,_ in rows])),(U,np.array([G(min(.99,x+.02),v)for v,_,x in rows]))]:m.ribbon(a,b,.02,10)
# Main center lawn: manually traced from image, stops well short of apparent horizon.
lawn_rows=[(.985,.465,.546),(.90,.400,.565),(.82,.340,.554),(.75,.280,.542),(.70,.230,.473),(.65,.190,.423),(.635,.181,.416)]
LA=np.array([G(x,v)for v,x,_ in lawn_rows]);LB=np.array([G(y,v)for v,_,y in lawn_rows]);m.ribbon(LA,LB,.026,3)
# Additional two curving planted beds in the right plaza. Width and depth uncertain.
beds=[[(.792,.61,.75),(.755,.57,.74),(.717,.525,.72),(.690,.51,.68),(.665,.54,.66)],[(.878,.77,.995),(.83,.788,.995),(.782,.753,.995),(.747,.745,.98)]]
for rows2 in beds:
 A=np.array([G(x,v)for v,x,_ in rows2]);B=np.array([G(y,v)for v,_,y in rows2]);m.ribbon(A,B,.026,3)
 for i in range(len(A)-1):
  m.segment(A[i],A[i+1],.22,.44,.36,7)
# Dense white rectangular fins with reddish timber cap, shot-visible left boundary.
rail=resample(L,.13);tang=np.gradient(rail,axis=0);tang/=np.linalg.norm(tang,axis=1)[:,None];outn=np.column_stack([-tang[:,1],tang[:,0]])
for p,t,n in zip(rail,tang,outn):
 m.box(world(p,.57),[t[0]*.033,0,t[1]*.033],[0,.57,0],[n[0]*.055,0,n[1]*.055],5)
for a,b in zip(rail[:-1],rail[1:]):m.segment(a,b,.98,.07,.16,6)
# Black short posts and rope on lawn's visible left edge. Not tall light fixtures.
posts=resample(LA,.95)
for p in posts:m.box(world(p,.25),[.021,0,0],[0,.25,0],[0,0,.021],8)
for a,b in zip(posts[:-1],posts[1:]):m.segment(a,b,.40,.01,.012,9)
# Far visible railing near photo y=0.61, behind plantings. Separate inferred placement.
far=np.array([G(i,.614)for i in np.linspace(.08,.98,24)]);rf=resample(far,.16);tt=np.gradient(rf,axis=0);tt/=np.linalg.norm(tt,axis=1)[:,None];nn=np.column_stack([-tt[:,1],tt[:,0]])
for p,t,n in zip(rf,tt,nn):m.box(world(p,.57),[t[0]*.033,0,t[1]*.033],[0,.57,0],[n[0]*.055,0,n[1]*.055],5)
for a,b in zip(rf[:-1],rf[1:]):m.segment(a,b,.98,.07,.16,6)
# Explicit simple procedural grass tufts, no photographic foliage cutouts.
rng=np.random.default_rng(1575)
for a,b,c,d in zip(LA[:-1],LB[:-1],LA[1:],LB[1:]):
 n=int(max(3,abs((b-a)[0]*(c-a)[1]-(b-a)[1]*(c-a)[0])*35))
 for k in range(n):
  u,v=rng.random(2);p=(1-u)*((1-v)*a+v*b)+u*((1-v)*c+v*d)
  for i in range(3):
   angle=rng.uniform(0,2*np.pi);r=np.array([math.cos(angle),math.sin(angle)]);s=rng.uniform(.018,.045);hh=rng.uniform(.09,.28);m.add([world(p-r*s,.027),world(p+r*s,.027),world(p+r*.09,hh)],[(0,1,2)],4)
photo_stats=m.save('photo-ground-candidate.npz')
# Ensure all annotated surface/fixture coordinates lie inside the explicitly
# inferred backing plane (ignore the backing vertices themselves).
xy=np.array(m.V)[:,[0,2]]-C
ff=xy@Fwd;rt=xy@Right
surfaceContained=bool(ff.min()>=back-1e-4 and ff.max()<=front+1e-4 and rt.min()>=lo-1e-4 and rt.max()<=hi+1e-4)
assert surfaceContained
# Analytical width/clearance checks are of candidate's own inferred geometry only.
wd=np.linalg.norm(L-U,axis=1);centers=resample(mid,.15)
checks=[]
for a in centers:
 _,dl,_=closest(a,L);_,dr,_=closest(a,U);checks.append(min(dl,dr))
# actual mapped river-bank nearest line from known polygon, not used as candidate guardrail.
qb,db,_=closest(np.zeros(2),bank)
report=dict(status='experimental single-photo geometry and mapped context; not calibrated multiview or complete route',
 photo={'source':'https://commons.wikimedia.org/wiki/File:Shanghai,_30_June_2024_(170).jpg','author':'メイド理世','license':'CC BY-SA 4.0','date':'2024-06-30 17:58:22 local','sha256':'e337cb70f154ea561d4d5c86977c4f8fbb6ba0482f80111ff514d67ad5c1b09c','cameraGPS':[lat,lon],'reportedHorizontalErrorM':22.1087,'reportedAltitudeM':12.7527,'trueHeadingDegrees':heading,'equivalentFocalMM':28,'imageSize':[4032,2268]},
 frame={'originWGS84':O,'cameraGlobalXZ':C.tolist(),'groundDatumY':base,'assumedDeckY':Y,'assumedEyeY':Y+eye,'assumedPitchDeg':2,'cameraHeadingMeasured':True,'cameraPositionGeotagNotMetric':True},
 map={'source':'OpenStreetMap contributors ODbL1.0','cycleWay':'https://www.openstreetmap.org/way/1167918418','footWay':'https://www.openstreetmap.org/way/964420082','bankWay':'https://www.openstreetmap.org/way/71118583','distanceToCyclewayM':dc,'distanceToBankM':db,'cycleClippedLengthM':float(arc(mc)[-1]),'footwayLengthM':float(arc(mf)[-1]),'assumedPathWidthM':3.0,'cycleIsBridgeLayer1':True,'bridgeHeightUnknown':True,'mappedContextMesh':map_stats},
 photoCandidate={'photoGroundMesh':photo_stats,'photoRedPathLengthM':float(arc(mid)[-1]),'rowWidthsM':wd.tolist(),'centerClearanceMinM':float(min(checks)),'clearanceSamples':len(checks),'allPrototypeVerticesInsideInferredBacking':surfaceContained,'inferredBackingAreaM2':(hi-lo)*(front-back),'candidateCenterlineXYZ':[world(x,eye)for x in centers],'nominalCameraXYZ':world(np.zeros(2),eye),'centerPathFitsFootCapsuleRadius0_25':bool(min(checks)>.25),'visibleMaterials':['red-brown walkway','pale gray paving','low gray granite seat edges','white vertical fence fins','reddish timber handrail','planted grass and low bollards with rope'],'estimatedPlanters':True,'allGeometryManuallyTraceConstrained':True},
 materials=Mats,limitations=['Image pose true heading EXIF, but GPS horizontal uncertainty 22m, unknown pitch and lens principal point, grade and eye height assumed; single-view depth cannot be recovered uniquely. Do not merge candidate and map ribbons as aligned geometry.','Far low-rise facade is not identified with confidence; geometry intentionally not reconstructed or labeled as the ferry terminal.','Observed dark posts are low rope supports, not established lamps; no invented tall lamp positions.','Large pale floor backing is explicitly inferred (not measured) and should be clipped to a verified map/terrain before enabling walking. Flat candidate patch only, visual path widths estimated; no physical collision engine or grade transition/actual continuous navigation verified.','No raw pixels embedded; no image textures. All dimensions derived from image rays with assumptions or generic procedural material geometry.','Only localized experiment, not continuous accessible route or verified 2026 conditions.'])
json.dump(report,open(D/'greenway-public.json','w'),indent=2)
print(json.dumps({'map':report['map'],'photoStats':photo_stats,'photoPathLength':report['photoCandidate']['photoRedPathLengthM'],'minimumClearance':min(checks),'rowWidths':wd.tolist()},indent=2))
