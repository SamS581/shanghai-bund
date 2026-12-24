"""Training-only targeted residual sky ghost audit after selected Pearl
replacement. Never cut neighboring scored building points; require repeated
strict sky evidence from geographically separated training panoramas.
"""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
base=Path('release321');m=json.load(open(base/'Full-scene/scene-manifest.json'));T=next(t for t in m['splat']['tiles'] if t['id']=='shared-far');O=np.array(T['originM']);prior=np.fromfile(base/'Full-scene'/T['pearlDuskKeepMask'],'u1').astype(bool)
with open(base/'Full-scene'/T['file'],'rb') as f:
 head=[]
 while True:
  s=f.readline().decode('ascii').strip();head.append(s)
  if s=='end_header':break
 n=int(next(s.split()[-1] for s in head if s.startswith('element vertex ')));cols=[s for s in head if s.startswith('property ')];A=np.fromfile(f,'<f4').reshape(n,len(cols))
P=A[:,:3]+O;axis=np.array(m['pearlLandmark']['axisXZ']);r=np.linalg.norm(P[:,[0,2]]-axis,axis=1)
# Select an angular neighborhood of the true landmark using actual training
# projection masks. This catches grossly misdepth-registered remnants.
ids=np.flatnonzero(prior&(P[:,1]>75)&(P[:,1]<520)&(P[:,0]>180));Q=P[ids]
proj=m['pearlLandmark']['projection'];nearVotes=np.zeros(len(ids),'u1')
for q in proj['sources']:
 dep=np.asarray(Image.open(base/'Full-scene'/q['depthFile']).convert('RGBA'));H,W=dep.shape[:2];mask=cv2.dilate(np.uint8(dep[:,:,3]>200),np.ones((31,31),np.uint8));R=np.array(q['rotationWorldToCamera']);K=np.array(q['intrinsicsNormalized']);pc=(Q-O)@R.T+q['translationLocal'];z=pc[:,2];u=np.rint((pc[:,0]/np.maximum(z,1)*K[0]+K[2])*W-.5).astype(int);v=np.rint((pc[:,1]/np.maximum(z,1)*K[1]+K[3])*H-.5).astype(int);ok=(z>0)&(u>=0)&(u<W)&(v>=0)&(v<H);nearVotes[ok]+=mask[v[ok],u[ok]]
near=(nearVotes>=4)|(r[ids]<160);ids=ids[near];Q=P[ids];N=len(ids)
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);picked=np.linspace(0,len(poses)-1,36).astype(int);sky=np.zeros(N,'u1');building=np.zeros(N,'u1');groups=np.zeros((N,6),'u1')
for j,k in enumerate(picked):
 q=poses[k];assert q['role']=='train';C=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld']);v=(Q-C)@R;d=np.linalg.norm(v,axis=1);az=np.arctan2(v[:,0],-v[:,2])%(2*np.pi);el=np.arcsin(np.clip(v[:,1]/d,-1,1));lab=np.asarray(Image.open('capture/train/'+q['id']+'-labels.png'));H,W=lab.shape
 u=np.floor(az*W/(2*np.pi)).astype(int)%W;y=np.clip(np.floor((.5-el/np.pi)*H).astype(int),0,H-1)
 strict=cv2.erode(np.uint8(lab==10),np.ones((5,5),np.uint8));s=(strict[y,u]>0);b=(lab[y,u]==2)|(lab[y,u]==3);sky+=s;building+=b;groups[:,min(5,j//6)]|=s.astype('u1')
# Absolute repeated sky votes AND zero building votes. Strong contradictory
# evidence, not a generic cleanup or geometry fill.
badLocal=(sky>=8)&(groups.sum(1)>=3)&(building==0)
bad=np.zeros(n,bool);bad[ids[badLocal]]=True;keep=prior&~bad
out=Path('pearl-ghost-329');out.mkdir(exist_ok=True);(out/'pearl-dusk-residual-329-keep.bin').write_bytes(keep.astype('u1').tobytes());report={'originalFar':n,'priorKept':int(prior.sum()),'targetNeighborhoodCandidates':N,'trainingViews':len(picked),'removed':int(bad.sum()),'newKept':int(keep.sum()),'criteria':'>=8 strict sky votes across >=3 geographically separated groups, zero actual building votes. 5px erosion; restricted tower angular/physical neighborhood. No holdout color or geometry used.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
