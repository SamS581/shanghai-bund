"""Register official intermediate panoramas against existing calibrated
three-view static tie points. Hold out 20% before pose solve. No assumed
new depth measurements: existing tie points anchor relative poses."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('report',type=Path);a=p.parse_args();cv2.setNumThreads(2)
src=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses']
tracks=json.load(open('data/reconstruction/mapillary-2026-sparse.json'))['threeViewTracks']
C=np.array([q['cameraLocalM'] for q in src]);R=np.array([q['rotationCameraToWorld'] for q in src])
uv=np.array([[o['pixel'] for o in t['observations']] for t in tracks])
def ray(p):
 az=p[...,0]/2048*2*np.pi;el=(.5-p[...,1]/1024)*np.pi
 return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
r=np.einsum('tij,ikj->tik',ray(uv),R);M=np.eye(3)-r[...,None]*r[...,None,:];X=np.linalg.solve(M.sum(1),np.einsum('tijk,ik->tj',M,C)[...,None])[...,0]
sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.008);descs=[]
def features(id):
 im=cv2.imread(str(a.frames/(id+'.jpg')));m=np.zeros(im.shape[:2],np.uint8);m[int(.28*1024):int(.57*1024),int(.52*2048):]=255
 k,d=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),m);return np.array([q.pt for q in k]),d
for j,q in enumerate(src):
 pt,d=features(q['id']);dist,ix=cKDTree(pt).query(uv[:,j]);descs.append((d[ix],dist))
bf=cv2.BFMatcher();m=json.load(open('data/bund-osm.json'));lat0,lon0=m['origin'];mx=111320*np.cos(np.radians(lat0))
more=[('1711232787134265',31.239643609868,121.48620799889,'17:09:50',0,1),('1923943142310508',31.239696799434,121.48621203046,'17:09:54',1,2)]
out=[]
for id,lat,lon,tm,i,j in more:
 points,desc=features(id);matches={};r0=Rotation.from_matrix(R[i]);r1=Rotation.from_matrix(R[j])
 R0=Rotation.from_rotvec(.5*(r1*r0.inv()).as_rotvec()).as_matrix()@R[i]
 c0=np.array([(lon-lon0)*mx,(C[i,1]+C[j,1])/2,(lat0-lat)*111125])
 def project(X,cc,rr):
  d=(X-cc)@rr;d/=np.linalg.norm(d,axis=-1,keepdims=True);return np.stack([(np.arctan2(d[...,0],-d[...,2])%(2*np.pi))*2048/(2*np.pi),np.arccos(np.clip(d[...,1],-1,1))*1024/np.pi],-1)
 pred=project(X,c0,R0)
 for k,(d,dist) in enumerate(descs):
  for tid in range(len(X)):
   if dist[tid]>.6:continue
   near=np.flatnonzero(np.linalg.norm(points-pred[tid],axis=1)<15)
   if len(near)<2:continue
   dists=np.linalg.norm(desc[near]-d[tid],axis=1);order=np.argsort(dists);best=int(near[order[0]])
   if dists[order[0]]<.8*dists[order[1]]:
    matches.setdefault(tid,[]).append((k,best,float(dists[order[0]])))
 ids=[];pixels=[]
 for tid,cand in matches.items():
  # require same keypoint in 2+ anchor descriptor queries, within 1.5px
  choices=[]
  for k,ix,di in cand:
   votes=sum(np.linalg.norm(points[ix]-points[z])<1.5 for _,z,_ in cand)
   if votes>=2:choices.append((votes,-di,ix))
  if choices:ids.append(tid);pixels.append(points[max(choices)[2]])
 ids=np.array(ids);pixels=np.array(pixels);print(id,len(ids),flush=True)
 rng=np.random.default_rng(2026);hold=np.sort(rng.choice(len(ids),max(5,len(ids)//5),replace=False));train=np.setdiff1d(np.arange(len(ids)),hold)
 def poses(q):return c0+q[:3],Rotation.from_rotvec(q[3:]).as_matrix()@R0
 def res(q):
  cc,rr=poses(q);p=project(X[ids[train]],cc,rr)
  return np.r_[(p-pixels[train]).ravel(),q/np.array([.6,.5,.8,.012,.012,.012])]
 fit=least_squares(res,np.zeros(6),loss='soft_l1',f_scale=1,max_nfev=100);cc,rr=poses(fit.x)
 errors=np.linalg.norm(project(X[ids],cc,rr)-pixels,axis=1);initial=np.linalg.norm(pred[ids]-pixels,axis=1)
 q={'id':id,'latitude':lat,'longitude':lon,'captureKey':'WS85oqDfABQcTmxRhGF0uv','captureTimeLocal':'2026-11-20T'+tm+'+08:00','sourceLink':f'https://www.mapillary.com/app/?pKey={id}','sha256':hashlib.sha256((a.frames/(id+'.jpg')).read_bytes()).hexdigest(),'exportSize':[2048,1024],'originalReportedSize':[7680,3840],'cameraLocalM':cc.tolist(),'rotationCameraToWorld':rr.tolist(),'trainingTracks':len(train),'holdoutTracks':len(hold),'heldoutMedianPixels':float(np.median(errors[hold])),'initialHeldoutMedianPixels':float(np.median(initial[hold])),'heldoutMaxPixels':float(np.max(errors[hold])),'gpsShiftM':float(np.linalg.norm(cc-c0))}
 print(q,flush=True)
 out.append(q)
a.report.write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0','poses':out,'limits':'Static sparse tie points from original three poses; independently withheld target observations but common geographic/vertical assumptions. Official public image downloads, 2-second intermediate frames.'},indent=2)+'\n')
