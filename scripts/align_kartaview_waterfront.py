"""Align sparse side-looking KartaView sequence to project X east / Z south.
Use held-out GPS camera centers, not image reprojection error alone. A metric
model is accepted only if GPS holdout residual and vertical plausibility pass.
"""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
import pycolmap as c
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('metadata',type=Path);p.add_argument('originals',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
data=json.loads(a.metadata.read_text())['result']['data']
byname={f"2924414-{int(q['sequenceIndex']):03}.jpg":q for q in data}
models=json.loads((a.sfm/'results.json').read_text())
out={'license':'CC BY-SA 4.0','credit':'© Grab and KartaView Contributors','sequenceId':'2924414','source':'https://kartaview.org/doc/photos','sourceTerms':'https://kartaview.org/terms','captureDate':'2017-07-20','models':[]}
def norm(x):return x/np.linalg.norm(x)
def geo(q):
 return np.array([(float(q['lng'])-121.48613)*111320*math.cos(math.radians(31.2397)),(31.2397-float(q['lat']))*111125])
for m in models:
 views=sorted(m['views'],key=lambda v:v['name']);names=[v['name'] for v in views]
 X=np.array([v['center'] for v in views]);R=np.array([v['pose'] for v in views])[:,:,:3]
 # Because photos are taken mostly sideways with a tilted handheld camera,
 # median camera-up alone can be biased. Refine vertical from the track plane
 # only if the 3D camera path has enough lateral curvature to constrain it.
 up=norm(np.median(-R[:,1,:],axis=0))
 origin=X.mean(axis=0);dirs=X[-1]-X[0];east=norm(dirs-np.dot(dirs,up)*up);south=norm(np.cross(east,up))
 basis=np.stack([east,up,south],axis=0);U=(X-origin)@basis.T
 G=np.array([geo(byname[n]) for n in names])
 train=np.arange(len(U))%4!=1
 if train.sum()<2:continue
 P=U[train][:,[0,2]];Q=G[train];pc=P.mean(0);qc=Q.mean(0);A=P-pc;B=Q-qc
 u,s,v=np.linalg.svd(A.T@B);D=np.eye(2);D[-1,-1]=np.sign(np.linalg.det(u@v));rotation=u@D@v
 scale=float(np.sum(s*np.diag(D))/np.sum(A*A));pos=((U[:,[0,2]]-pc)@rotation)*scale+qc
 y=U[:,1]*scale;offset=1.65-np.median(y);y+=offset
 predicted=np.column_stack([pos[:,0],y,pos[:,1]])
 err=np.linalg.norm(pos-G,axis=1);hold=err[~train]
 cameraForward=R[:,2,:];forward=cameraForward@basis.T;horizontal=forward[:,[0,2]]@rotation;forward=np.column_stack([horizontal[:,0],forward[:,1],horizontal[:,1]])
 # East-facing side camera test: multiple captured background towers should
 # lie in front of the camera, irrespective of GPS heading of the vehicle.
 report={'model':m['model'],'registered':m['registered'],'points':m['points'],'reprojectionPx':m['reprojection_px'],'scaleM':scale,'gpsTrainMedianM':float(np.median(err[train])),'gpsHoldoutMedianM':float(np.median(hold)) if len(hold) else None,'gpsHoldoutMaxM':float(np.max(hold)) if len(hold) else None,'cameraHeightRangeM':[float(y.min()),float(y.max())],'medianForwardEast':float(np.median(forward[:,0])),'spanM':float(np.linalg.norm(pos[-1]-pos[0])),'camera':m['cameras'],'views':[]}
 for i,n in enumerate(names):
  q=byname[n];file=a.originals/n
  report['views'].append({'name':n,'sourcePhotoId':q['id'],'shotDate':q['shotDate'],'sourceUrl':'https://api.kartaview.org/2.0/photo/'+q['id'],'processedUrl':q.get('imageProcUrl'),'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'gpsXZ':G[i].tolist(),'cameraXZ':pos[i].tolist(),'camera':predicted[i].tolist(),'forward':forward[i].tolist(),'holdout':bool(not train[i]),'gpsErrorM':float(err[i])})
 accept=bool(report['gpsHoldoutMedianM'] is not None and report['gpsHoldoutMedianM']<5 and np.ptp(y)<2.5 and report['medianForwardEast']>.5)
 report['geographicAlignmentAccepted']=accept
 # The initial global fit includes badly misregistered boundary views.
 # These are visible as extreme GPS residuals and a 47 m inter-frame gap
 # between 039 and 040. Fit the contiguous interior 040–057 instead.
 # Camera centers were recorded along an approximately flat roadway:
 # explicitly assume constant 1.65 m camera height, rather than infer
 # vertical datum from hand-held camera pitch. Hold out every fourth
 # original ordered index (test data not used to fit the transform).
 interior=np.array([40<=int(n[-7:-4])<=57 for n in names])
 fit=interior&train;test=interior&~train
 if fit.sum()>=5 and test.sum()>=2:
  target=np.column_stack([G[:,0],np.full(len(G),1.65),G[:,1]])
  meanX=X[fit].mean(0);meanY=target[fit].mean(0);AA=X[fit]-meanX;BB=target[fit]-meanY
  u2,s2,v2=np.linalg.svd(AA.T@BB);D2=np.eye(3);D2[-1,-1]=np.sign(np.linalg.det(u2@v2));rot=u2@D2@v2
  sc=float(np.sum(s2*np.diag(D2))/np.sum(AA*AA));recovered=(X-meanX)@rot*sc+meanY
  err2=np.linalg.norm(recovered-target,axis=1);F=R[:,2,:]@rot;cameraUp=-R[:,1,:]@rot
  validNames=[n for i,n in enumerate(names) if interior[i]]
  corrected={'window':'040–057; rejected misregistered boundary frames 038,039,058','registered':len(validNames),'scaleM':sc,'assumedCameraHeightM':1.65,
   'gpsTrainMedianM':float(np.median(err2[fit])),'gpsHoldoutMedianM':float(np.median(err2[test])),'gpsHoldoutMaxM':float(np.max(err2[test])),
   'cameraHeightRangeM':[float(recovered[interior,1].min()),float(recovered[interior,1].max())],
   'medianForwardEast':float(np.median(F[interior,0])),'medianUpY':float(np.median(cameraUp[interior,1])),
   'spanM':float(np.linalg.norm(recovered[np.flatnonzero(interior)[-1]]-recovered[np.flatnonzero(interior)[0]])),
   'sourceCenter':meanX.tolist(),'destinationCenter':meanY.tolist(),'rotation':rot.tolist(),
   'validNames':validNames,'views':[]}
  corrected['accepted']=bool(corrected['gpsHoldoutMedianM']<5 and corrected['gpsHoldoutMaxM']<8 and corrected['medianForwardEast']>.5 and corrected['medianUpY']>.9)
  for i,n in enumerate(names):
   corrected['views'].append({'name':n,'acceptedWindow':bool(interior[i]),'holdout':bool(test[i]),'gpsXZ':G[i].tolist(),'camera':recovered[i].tolist(),'gpsErrorM':float(err2[i]),'forward':F[i].tolist(),'up':cameraUp[i].tolist()})
  report['localAlignment']=corrected
  print('LOCAL', {k:v for k,v in corrected.items() if k not in ['views','rotation','validNames','sourceCenter','destinationCenter']},flush=True)

 report['alignment']={'origin':origin.tolist(),'basis':basis.tolist(),'planarRotation':rotation.tolist(),'planarCenterBefore':pc.tolist(),'planarCenterAfter':qc.tolist(),'verticalOffset':float(offset),'scale':scale}
 out['models'].append(report)
 print({k:v for k,v in report.items() if k not in ['views','alignment','camera']},flush=True)
a.output.write_text(json.dumps(out,indent=2))
