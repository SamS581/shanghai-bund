"""Fit one global similarity for the nine-image owner night SfM network,
retaining all relative rotations and intrinsics; holdout image landmark
observations excluded from optimization."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
def main():
 p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('metadata',type=Path);p.add_argument('manual',type=Path);p.add_argument('osm',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 model=next(m for m in json.load(open(a.sfm)) if m['model']==2);views=model['views'];meta={r['relativeImage']:r for r in json.load(open(a.metadata))};marked={r['name']:r for r in json.load(open(a.manual))['views']};osm=json.load(open(a.osm));lat0,lon0=osm['origin'];mx=111320*np.cos(np.radians(lat0));P=[]
 for id in ['40778038','10691100','165792123']:
  b=next(b for b in osm['east'] if b['id']==id);x,z=(817.2718,-218.8545) if id=='40778038' else np.array(b['ring']).mean(axis=0);P.append([x,b['height'],z])
 P.extend([[817.2718,263,-218.8545],[817.2718,90,-218.8545]]);P=np.asarray(P);C=np.array([v['center'] for v in views]);R=np.array([v['pose'][:3] for v in views])[:,:,:3]
 B=np.array([[(meta[v['name']]['gpsLon']-lon0)*mx,-1.5,(lat0-meta[v['name']]['gpsLat'])*111125] for v in views]);names=[Path(v['name']).stem for v in views]
 intr=[]
 for v in views:
  key=str(v.get('cameraId',v.get('camera_id',v.get('camera'))));cam=model['cameras'][key]
  f,cx,cy,k=cam['params'];intr.append([f*.5,cx*.5,cy*.5,k,cam['width']//2,cam['height']//2])
 intr=np.asarray(intr)
 ids=[i for i,n in enumerate(names) if n in marked and marked[n]['role']=='train'];hold=[i for i,n in enumerate(names) if n in marked and marked[n]['role']=='holdout'];assert len(ids)==4 and len(hold)==2
 estimates=np.array([np.array(marked[names[i]]['worldToCamera']).T@R[i] for i in ids]);W0=Rotation.from_matrix(estimates).mean().as_matrix()
 X=C@W0.T;Xc=X-X.mean(0);Bc=B-B.mean(0);s0=np.sum(Xc[:,::2]*Bc[:,::2])/np.sum(Xc[:,::2]**2);assert s0>0;t0=B.mean(0)-s0*X.mean(0)
 def geometry(q):
  W=Rotation.from_rotvec(q[:3]).as_matrix()@W0;s=s0*np.exp(q[3]);t=t0+q[4:7];return W,s,t,s*C@W.T+t,R@W.T
 def projections(q):
  W,s,t,CC,RR=geometry(q);d=np.einsum('nij,nkj->nki',RR,P[None]-CC[:,None]);xy=d[...,:2]/d[...,2:];return xy*intr[:,None,0,None]*(1+intr[:,None,3,None]*np.sum(xy**2,axis=-1,keepdims=True))+intr[:,None,1:3]
 def error(q,ix=ids):
  W,s,t,CC,RR=geometry(q);gps=(CC[:,::2]-B[:,::2])/4;vertical=(CC[:,1]-B[:,1])/7;uv=projections(q);landmarks=[]
  for i in ix:
   marks=np.array(marked[names[i]]['marks800']);landmarks.extend(((uv[i,[1,2,3]]-marks[[1,2,3]])/3.5).ravel());landmarks.append((uv[i,4,0]-marks[4,0])/4)
  return np.r_[gps.ravel(),vertical,landmarks,q[:3]/.1,q[3]/.12]
 start=np.zeros(7);fit=least_squares(error,start,loss='soft_l1',f_scale=1.5,max_nfev=150,x_scale='jac');W,s,t,CC,RR=geometry(fit.x);uv=projections(fit.x);gps=np.linalg.norm(CC[:,::2]-B[:,::2],axis=1)
 report=[]
 for i,n in enumerate(names):
  r={'name':n,'role':'holdout' if n in ('IMG_4576','IMG_4581') else 'train','cameraLocalM':CC[i].tolist(),'worldToCamera':RR[i].tolist(),'focalPixels':intr[i,0],'cx':intr[i,1],'cy':intr[i,2],'radial':intr[i,3],'width':int(intr[i,4]),'height':int(intr[i,5]),'gpsResidualM':float(gps[i])}
  if n in marked:
   obs=np.array(marked[n]['marks800']);r['landmarkRMSPx']=float(np.sqrt(np.mean(np.sum((uv[i,[1,2,3]]-obs[[1,2,3]])**2,axis=1))));r['lowerSphereHeldoutVerticalErrorPx']=float(abs(uv[i,4,1]-obs[4,1]));r['projected800']=uv[i].tolist()
  report.append(r);print(n,round(gps[i],1),r.get('landmarkRMSPx'),flush=True)
 result={'registeredViews':len(views),'sfmPointRecords':model['points'],'sfmReprojectionPx':model['reprojection_px'],'scale':float(s),'rotation':W.tolist(),'translation':t.tolist(),'gpsMedianM':float(np.median(gps)),'maxGpsResidualM':float(gps.max()),'trainingLandmarkMedianRMSPx':float(np.median([report[i]['landmarkRMSPx'] for i in ids])),'independentPoseLandmarkMedianRMSPx':float(np.median([report[i]['landmarkRMSPx'] for i in hold])),'views':report,'limits':'Global Sim3 retains relative SfM geometry and intrinsics, nominal landmarks and approximate water-relative vertical datum. No color holdout used in landmark optimization. Private camera coordinates stay local.'};a.out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='views'})
if __name__=='__main__':main()
