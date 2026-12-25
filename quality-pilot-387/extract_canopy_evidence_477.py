"""Fuse frozen cross-supported training vegetation depth to measured canopy
envelopes, keeping every fifth map for independent 3D support. No heldout
whole panorama used. Voxelization protects dense repeated views from dominance."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');m=json.load(open('release382/Full-scene/scene-manifest.json'));poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];path=np.array(m['splat']['routePointsM']);path=path[np.argsort(path[:,2])]
def gy(P):
 x,z=P[:,0],P[:,2];a,b,c=m['pavement']['planeYXZ'];g=a*x+b*z+c
 for b0 in m['pavement']['planeBands']:
  a,b,c=b0['planeYXZ'];lo,hi=b0['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);g=g*(1-t)+(a*x+b*z+c)*t
 return g
P=[];cams=[]
for k,q in enumerate(poses):
 f=Path('capture/depth')/(q['id']+'.npz')
 if not f.exists():continue
 a=np.load(f);h,w=a['shape'];ix=a['index'];dep=a['depth'];az=(ix%w+.5)/w*2*np.pi;el=(.5-(ix//w+.5)/h)*np.pi;R=np.asarray(q['rotationCameraToWorld']);r=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)@R.T
 X=np.asarray(q['cameraLocalM'])+r*dep[:,None];lab=np.asarray(Image.open(Path('capture/train',q['id']+'-labels.png')).resize((w,h),Image.Resampling.NEAREST)).ravel()[ix];height=X[:,1]-gy(X);cross=X[:,0]-np.interp(X[:,2],path[:,2],path[:,0])
 ok=(a['agree']>=2)&(dep>3)&(dep<45)&(lab==8)&(height>2.0)&(height<22)&(cross<-3)&(cross>-35)&(X[:,2]>-201.5)&(X[:,2]<294)
 if ok.any():P.append(X[ok].astype('f4'));cams.append(np.full(ok.sum(),k,'i2'))
P=np.concatenate(P);cams=np.concatenate(cams);voxel=np.floor(P/.5).astype('i4');tr=cams%5!=2;te=~tr;u,ix=np.unique(voxel[tr],axis=0,return_inverse=True);support=np.bincount(np.unique(np.column_stack([ix,cams[tr]]),axis=0)[:,0],minlength=len(u));V=(u[support>=3]+.5)*.5
tree=cKDTree(V);dist,_=tree.query(P[te],workers=2);d={'trainingCameras':len(np.unique(cams[tr])),'reservedDepthMapCameras':len(np.unique(cams[te])),'crossSupportedVegetationSamples':len(P),'trainSamples':int(tr.sum()),'reservedMapSamples':int(te.sum()),'halfMeterVoxelsSupportedBy3UniqueTrainingCameras':len(V),'medianReservedPointToVoxelM':float(np.median(dist)),'reservedPointsWithin1M':float(np.mean(dist<1)),'limits':'Semantic class 8, cross-supported actual training stereo, 0.5m voxels, not full canopy scan. Every fifth training depth map reserved.'}
np.savez_compressed(p/'canopy-evidence-477.npz',voxelCenters=V.astype('f4'),voxelSupport=support[support>=3].astype('u2'),reservedPoints=P[te][::5],reservedCamera=cams[te][::5]);(p/'canopy-evidence-477-report.json').write_text(json.dumps(d,indent=2));print(d,flush=True)
