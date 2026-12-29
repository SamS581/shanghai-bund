"""Estimate anonymous rough regional population density from training-only
semantic person components. Only coarse counts retained; no persistent
positions, identities, or tracking. Use as guidance for fictional crowd assets."""
import numpy as np,json,zipfile,io
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.asarray([q['cameraLocalM'] for q in P]);D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.array(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));cen=V[:,15,:];tree=cKDTree(cen[:,:2]);U=V[:,-1,:2]-cen[:,:2];U/=np.linalg.norm(U,axis=1)[:,None];width=np.linalg.norm(V[:,-1,:2]-V[:,0,:2],axis=1);F=json.load(open(R/'original-corridor-third-landward-fit-private.json'));ext=np.asarray(F['width']);rows=[];counts=[]
for i,q in enumerate(P):
 if q['role']!='train' or not 52<=i<=92:continue
 cam=C[i][[0,2,1]]*[1,-1,1];_,near=tree.query(cam[:2]);ground=cen[near,2]
 L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{q['id']}-labels.png"))));h,w=L.shape;lab,n=ndimage.label(L==11);boxes=ndimage.find_objects(lab);aggregate=np.zeros((int(np.ceil((ss[-1]-ss[0])/10)),3),np.int32)
 for j,b in enumerate(boxes):
  if b is None:continue
  y,x=b;hh=y.stop-y.start;ww=x.stop-x.start
  if hh<5 or ww<2 or hh>h*.45:continue
  m=lab[b]==j+1
  if m.sum()<12:continue
  # bottom-center of component; occluded feet and adjacent persons remain approximate
  foot=np.where(m)[0].max();fx=np.median(np.where(m[foot])[0])+x.start+.5;fy=foot+y.start+.5;t=(fx/w-.5)*2*np.pi;e=(.5-fy/h)*np.pi;d=np.array([-np.sin(t)*np.cos(e),np.sin(e),np.cos(t)*np.cos(e)])@np.asarray(q['rotationCameraToWorld']).T;d=d[[0,2,1]]*[1,-1,1]
  if d[2]>=-.08:continue
  dist=(ground-cam[2])/d[2]
  if not 2<dist<24:continue
  p=cam+d*dist;_,k=tree.query(p[:2]);lat=(p[:2]-cen[k,:2])@U[k];half=width[k]/2
  if not (-half-.3<lat<half+ext[k]+.3) or abs(ss[k]-ss[near])>22:continue
  band=0 if lat<-half+1.7 else (2 if lat>half-1.2 else 1);a=int(np.clip((ss[k]-ss[0])/10,0,len(aggregate)-1));aggregate[a,band]+=1
 # record only coarse count of detected connected components
 rows.append(i);counts.append(aggregate)
A=np.asarray(counts);S=[]
for k in range(A.shape[1]):
 b=A[:,k,:];v=b.sum(1)>0
 S.append(dict(relativeSegment=k,observingTrainingImages=int(v.sum()),medianVisibleConnectedComponentsByBand=np.median(b[v],axis=0).tolist() if np.any(v) else [0,0,0],maximumVisibleComponents=int(b.sum(1).max())))
out=dict(sourceViews=len(rows),segments=S,limits='Semantic person component counts are lower bounds under occlusion and mergers, not survey-certified occupancy; synthetic anonymous crowd only. No individual positions or tracks saved.')
(R/'original-corridor-third-anonymous-visitor-density-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
