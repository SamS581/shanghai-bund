"""Training-only multi-view negative geometry evidence. Do not treat missing
semantic pixels as empty space. Reject only points repeatedly seen strictly
inside sky across geographically separated groups, with no contradictory
building votes. Evaluate the independent held-out pictures before selection."""
import argparse,json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from photoreal_ply import export_ply
p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('capture',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
cv2.setNumThreads(1)
f=np.load(a.model);P=f['means'].astype('f4');O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996],np.float32);world=P+O;N=len(P)
views=sorted([q for q in json.load(open(a.capture/'poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2])
# Seven separated geographic groups; use one entire original training
# panorama per 12 m, not many near-identical adjacent captures.
chosen=[]
for q in views:
 if not chosen or q['cameraLocalM'][2]-chosen[-1]['cameraLocalM'][2]>=12:chosen.append(q)
sky=np.zeros(N,'u2');building=sky.copy();skyGroups=np.zeros((7,N),'u1');bGroups=skyGroups.copy()
zmin,zmax=views[0]['cameraLocalM'][2],views[-1]['cameraLocalM'][2]
for q in chosen:
 C=np.asarray(q['cameraLocalM'],np.float32);Q=np.asarray(q['rotationCameraToWorld'],np.float32)
 # Native panorama row-vector world-to-camera convention, matching stereo.
 v=(world-C)@Q;n=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi));lat=np.arcsin(np.clip(v[:,1]/np.maximum(n,1e-5),-1,1))
 lab=np.asarray(Image.open(a.capture/'train'/(q['id']+'-labels.png')))
 H,W=lab.shape;X=np.clip((u*W/(2*np.pi)).astype(int),0,W-1);Y=np.clip(((.5-lat/np.pi)*H).astype(int),0,H-1)
 # 5px erosion: ignore silhouette edge, disputed/unlabeled classes and
 # foreground occlusion. Strong sky evidence only at positive elevation.
 ss=cv2.erode(np.uint8(lab==10),np.ones((11,11),np.uint8));bb=cv2.erode(np.uint8(lab==2),np.ones((3,3),np.uint8))
 S=(ss[Y,X]>0)&(world[:,1]>C[1]+7)&(n>180);B=bb[Y,X]>0
 g=min(6,int((C[2]-zmin)/(zmax-zmin)*7));sky+=S;building+=B;skyGroups[g]|=S;bGroups[g]|=B
G=skyGroups.sum(0);BG=bGroups.sum(0)
# No building contradiction permitted; two spatially separate 70m
# groups must observe strict sky, with at least four distinct views.
bad=(sky>=4)&(G>=2)&(building==0)&(BG==0)
# Record alternate thresholds but freeze this conservative criterion.
keep=~bad;keys=['means','scales','quats','opacities','sh'];out={k:f[k][keep] for k in keys}
np.savez_compressed(a.out/'candidate.npz',**out,step=np.array(0));export_ply(a.out/'candidate.npz',a.out/'shared-far-sky-carved-310.ply')
np.savez_compressed(a.out/'audit.npz',sky=sky,building=building,groupCount=G,buildingGroupCount=BG,removed=bad)
r={'trainPanoramas':len(chosen),'geographicGroups':7,'total':N,'removed':int(bad.sum()),'remaining':int(keep.sum()),'multipleSkyGroups':int((G>=2).sum()),'skyAndBuildingConflict':int(((G>=2)&(BG>0)).sum()),'criterion':'>=4 strict sky votes, >=2 geographically separated groups, zero building votes; 11px sky erosion, positive elevation, >180m range. Geometry only; independent holdout comparison required.'}
(a.out/'report.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
