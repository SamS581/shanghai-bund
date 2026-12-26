import numpy as np,json
from pathlib import Path

D=Path(__file__).resolve().parent
H=D.parent/'shanghai-118f-single-skin-candidate'
nav=np.load(H/'shanghai-118f-nav-candidate.npz');old=np.load(H/'shanghai-118f-single-skin-mesh.npz');new=np.load(D/'gallery-fixture-mesh.npz')
spec=json.load(open(D/'geometry-public.json'));Y=spec['floorY'];TOP=spec['ceilingY']
V=new['vertices'];F=new['triangles'];M=new['material_ids'];G=new['group_ids'];groups=new['group_names'].tolist()
T=V[F];A=T[:,0];E1=T[:,1]-A;E2=T[:,2]-A
def hit(p,d):
 d=np.array(d,float);d=d/np.linalg.norm(d);g=np.cross(d,E2);a=np.einsum('ij,ij->i',E1,g)
 with np.errstate(divide='ignore',invalid='ignore'):
  s=p-A;u=np.einsum('ij,ij->i',s,g)/a;q=np.cross(s,E1);w=np.einsum('ij,j->i',q,d)/a;t=np.einsum('ij,ij->i',E2,q)/a
  ok=(np.abs(a)>1e-9)&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)&(t>1e-5)&np.isfinite(t)
 if not ok.any():return None
 t[~ok]=np.inf;i=np.argmin(t);return {'group':groups[G[i]],'distance':float(t[i])}
# all previous successful roof rays must remain physically clear
prior=json.load(open(D.parent/'shanghai-twin-upper-roofs-candidate'/'roof-view-camera-audit-public.json'))
tar={'jinTip':[1452.67348836,417.07,272.56531088],'jinHighestTerrace':[1452.67348836,365.6,272.56531088],'swfcCrest':[1609.15475566,488.57,347.67330285],'swfc97Bridge':[1609.15475566,435.57,347.67330285]}
rays=[]
for c in prior['candidateViews']:
 p=np.array(c['cameraWorldXYZ'])
 for ray in c['rays']:
  if ray['clearOfOpaqueCandidate']:
   h=hit(p,np.array(tar[ray['target']])-p);rays.append({'camera':c['name'],'target':ray['target'],'newHit':h})
assert all(r['newHit'] is None for r in rays),rays
# Existing primary cameras: focus ray unchanged or new floor overlay only to old ray floor.
cams=json.load(open(H/'shanghai-118f-single-skin-public.json'))['cameras'];centerRays=[]
for k,c in cams.items():
 p=np.array(c['cameraWorldM']);h=hit(p,c['forwardWorld']);centerRays.append({'camera':k,'newHit':h})
assert all(r['newHit'] is None or r['newHit']['group'] in ['floor','ceiling'] for r in centerRays)
def inside(p,R):
 x,y=p; xx,yy=R.T; X,Y=np.roll(xx,-1),np.roll(yy,-1)
 with np.errstate(divide='ignore',invalid='ignore'):
  return bool(np.sum(((yy>y)!=(Y>y))&(x<(X-xx)*(y-yy)/(Y-yy)+xx))%2)
def boundarydist(p,R):
 x=R;v=np.roll(R,-1,axis=0)-x;t=np.clip(np.sum((p-x)*v,axis=1)/np.sum(v*v,axis=1),0,1)
 return float(np.min(np.linalg.norm(x+v*t[:,None]-p,axis=1)))
fixture=np.isin(G,[groups.index('binocular'),groups.index('touch-console')]);points=V[np.unique(F[fixture])][:,[0,2]]
outer,inner=nav['outer_boundary'],nav['inner_boundary']
minOuter=min(boundarydist(v,outer) for v in points);minInner=min(boundarydist(v,inner) for v in points)
assert all(inside(v,outer) and not inside(v,inner) for v in points)
# clearance of entire inherited centerline from occupied fixture xy points, considering conservative per-station disk radius
dists=[]
for k in spec['stations']:
 p=np.array(k['centerWorld'])[[0,2]];radius=.42 if k['kind']=='touch-console' else .34
 d=np.linalg.norm(nav['walk_centerline']-p,axis=1).min()-radius;dists.append(float(d))
assert min(dists)>1.5
# ray downward and upward from centerline finds only true finished floor and ceiling
support=[]
for p in nav['walk_centerline']:
 o=[p[0],Y+1.65,p[1]];d=hit(o,[0,-1,0]);u=hit(o,[0,1,0]);support.append(d is not None and d['group']=='floor' and abs(d['distance']-1.646)<1e-4 and u is not None and u['group'] in ['ceiling','ceiling-recess'])
assert all(support)
report={'roofPreviouslyClearRays':len(rays),'allRemainClear':True,'rayDetails':rays,'existingCameraCenterRays':centerRays,'centerlineFloorAndCeilingChecks':len(support),'allCenterlineSupported':True,'stationMinGlassM':minOuter,'stationMinCoreM':minInner,'stationMinCenterlineClearRadiusM':min(dists),'stationsInsideRing':True,'limits':'Candidate geometry only; source-informed material and approximate placements; no actual rendered integration or exact as-built plans.'}
(D/'fixture-audit-public.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['rayDetails','existingCameraCenterRays']})
