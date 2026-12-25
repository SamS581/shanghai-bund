"""Anonymous semantic occupancy evidence from training source panoramas.
Project short spatial bands on the raised seating zone/near promenade;
count person-class coverage across viewpoints, not person identity,
tracking, exact count or reconstruction. Used only for density simulation."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');o=p/'central-crowd-769';o.mkdir(exist_ok=True);D=np.load(p/'central-garden-747/seat-profile-748-private.npz');pr=D['profile'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);P=json.load(open('capture/poses.json'))['poses'];train=[q for q in P if q['role']=='train' and -35<q['cameraLocalM'][2]<110];z=np.arange(-9.5,75.6,.5);x=np.interp(z,pr[:,0],pr[:,1]);g=np.interp(z,pr[:,0],pr[:,2])
# Torso samples of plausible seated/standing positions. Lower elevated
# camera does not permit reliable instance correspondence; occupancy prior only.
def points(dx,dy):
 X,Y,Z=np.broadcast_arrays(x[:,None,None]+np.array(dx)[None,:,None],g[:,None,None]+np.array(dy)[None,None,:],z[:,None,None]);return np.stack([X,Y,Z],-1)
zones={'seatingEdge':points([-.20,.05,.30],[.68,.90,1.12]),'standingNearSeat':points([.8,1.1,1.4],[.65,1.1,1.5]),'outerPromenade':points([2.1,2.5,2.9],[.7,1.15,1.57])}
rows={}
for name,V in zones.items():
 num=np.zeros(len(z));den=np.zeros(len(z));versions=[]
 for q in train:
  C=np.array(q['cameraLocalM']);Y=(V-C)@np.array(q['rotationCameraToWorld']);D0=np.linalg.norm(Y,axis=-1);U=np.arctan2(Y[...,0],-Y[...,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(Y[...,1]/D0,-1,1))/np.pi;lab=np.array(Image.open(Path('capture/train')/(q['id']+'-labels.png')));u=np.clip((U*lab.shape[1]).astype(int),0,lab.shape[1]-1);vv=np.clip((v*lab.shape[0]).astype(int),0,lab.shape[0]-1);eligible=(D0>5)&(D0<25)&(abs(V[...,2]-C[2])<20);a=eligible&np.isin(lab[vv,u],[11,12]);num+=a.sum((1,2));den+=eligible.sum((1,2))
 prob=num/np.maximum(den,1);rows[name]=prob;versions.append(prob)
res=np.c_[z,*[rows[k] for k in zones]];np.savez_compressed(o/'occupancy-private.npz',stations=z,probabilities=res[:,1:],zoneNames=np.array(list(zones)))
r={'trainingCameras':len(train),'stationSamples':len(z),'stationSpacingM':.5,'zoneCoverage':{k:{'mean':float(np.mean(v)),'median':float(np.median(v)),'p90':float(np.percentile(v,90))} for k,v in rows.items()},'limits':'Person-class projected torso sample occupancy in multiple source views; occlusion and dynamic movement mean this is neither people count nor identities. Use as conservative relative simulated density, no source person geometry copied.'};(o/'occupancy-769-public.json').write_text(json.dumps(r,indent=2));print(r)
