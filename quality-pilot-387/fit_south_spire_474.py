"""Triangulate visually identified crown tip and upper shoulder from three
unique training stations, each with two native perspective crops. Independent
reserved crop not used in this fit; same-photo repeated crop not independent."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');D=p/'south-city-sources-466';s=json.load(open(D/'manifest.json'))['sources']
tracks={'spireTop':[(602,671),(552,621),(548.5,529.5),(952,674),(901,623),(895,535)],
'crownBaseCentre':[(600,707),(547,667),(544,592),(951,708),(899,668),(899,596)]}
report={}
for key,xy in tracks.items():
 C=[];V=[]
 for q,(u,v) in zip(s,xy):
  w,h=q['imageSize'];fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[w,h,w,h];R=np.asarray(q['rotationWorldToCamera']);r=np.array([(u+.5-cx)/fx,(v+.5-cy)/fy,1.])@R;r/=np.linalg.norm(r);V.append(r);C.append(q['cameraWorldM'])
 C=np.asarray(C);V=np.asarray(V)
 def solve(ids):
  a=np.eye(3)-V[ids,:,None]*V[ids,None,:];return np.linalg.solve(a.sum(0),(a@C[ids,:,None]).sum(0).ravel())
 X=solve(np.arange(6));err=[]
 for q,(u,v) in zip(s,xy):
  f=np.asarray(q['rotationWorldToCamera'])@(X-np.asarray(q['cameraWorldM']));w,h=q['imageSize'];fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[w,h,w,h];err.append(float(np.hypot(f[0]/f[2]*fx+cx-u-.5,f[1]/f[2]*fy+cy-v-.5)))
 leave=[solve(np.array([j for j in range(6) if j%3!=i])).tolist() for i in range(3)]
 report[key]={'worldM':X.tolist(),'nativePixelResiduals':err,'medianResidualPx':float(np.median(err)),'uniqueStations':len(set(q['photoId'] for q in s)),'leaveOneStationOutWorldM':leave}
# Shared vertical axis constrained jointly. Repeated crop pairs are one
# observation station; equal station weight across all three.
A=[];B=[]
for k,(key,xy) in enumerate(tracks.items()):
 for q,(u,v) in zip(s,xy):
  w,h=q['imageSize'];fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[w,h,w,h];R=np.asarray(q['rotationWorldToCamera']);r=np.array([(u+.5-cx)/fx,(v+.5-cy)/fy,1.])@R;r/=np.linalg.norm(r);P=np.eye(3)-r[:,None]*r[None,:];J=np.zeros((3,4));J[0,0]=1;J[2,1]=1;J[1,2+k]=1;A.extend(P@J);B.extend(P@np.asarray(q['cameraWorldM']))
q=np.linalg.lstsq(A,B,rcond=None)[0];report['verticalAxisFit']={'xM':float(q[0]),'zM':float(q[1]),'topM':float(q[2]),'shoulderM':float(q[3]),'crownHeightM':float(q[2]-q[3])}
# nearest solid footprint in actual map
def dist(ring,pt):
 r=np.asarray(ring);q=np.roll(r,-1,axis=0);v=q-r;t=np.clip(((pt-r)*v).sum(1)/np.maximum((v*v).sum(1),1e-8),0,1);d=np.linalg.norm(r+t[:,None]*v-pt,axis=1).min()
 cross=((r[:,1]>pt[1])!=(q[:,1]>pt[1]))&(pt[0]<(q[:,0]-r[:,0])*(pt[1]-r[:,1])/(q[:,1]-r[:,1]+1e-12)+r[:,0]);return 0. if cross.sum()%2 else float(d)
b=json.load(open(p/'osm-south-466/buildings-466.json'))['buildings']
pos=report['spireTop']['worldM'];pt=np.asarray([pos[0],pos[2]]);near=sorted((dist(x['ring'],pt),x.get('id'),x.get('height'),x.get('name'),x.get('ring')) for x in b)[:6]
report['nearestMappedFootprints']=[{'distanceM':a,'id':i,'heightM':h,'name':n,'ring':r} for a,i,h,n,r in near]
(p/'south-spire-474-fit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
