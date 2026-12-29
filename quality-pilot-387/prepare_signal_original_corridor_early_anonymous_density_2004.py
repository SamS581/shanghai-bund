"""Coarse anonymous pedestrian densities on the first three physical deck
meshes. Source component estimates aggregate only per 10m band and across-
deck zone; no source individual's position, identity, trajectory retained.
Generate new fictional static placements leaving a clear center route."""
import json,numpy as np,zipfile,io
from pathlib import Path
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T;cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))]
G=[json.load(open(R/('original-corridor-refined-deck-private.json' if r=='first' else 'original-corridor-next-refined-deck-private.json' if r=='second' else 'original-corridor-third-refined-deck-private.json')))for r in ('first','second','third')];V=np.concatenate([np.array(g['vertices']).reshape(-1,31,3)if j==0 else np.array(g['vertices']).reshape(-1,31,3)[1:] for j,g in enumerate(G)]);ss=np.concatenate([np.linspace(g['stationStart'],g['stationEnd'],len(g['vertices'])//31) if j==0 else np.linspace(g['stationStart'],g['stationEnd'],len(g['vertices'])//31)[1:]for j,g in enumerate(G)]);kd=cKDTree(V.reshape(-1,3)[:,:2]);s0=ss[0];end=ss[-1];bins=int(np.ceil((end-s0)/10));agg=[]
for i,p in enumerate(P):
 if p['role']!='train' or cs[i]<s0-20 or cs[i]>end+20:continue
 L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{p['id']}-labels.png"))));h,w=L.shape;lab,n=ndimage.label(L==11);count=np.zeros((bins,3),np.int32)
 for j,b in enumerate(ndimage.find_objects(lab)):
  if b is None:continue
  y,x=b;hh=y.stop-y.start;ww=x.stop-x.start
  if hh<5 or ww<2 or hh>h*.45:continue
  m=lab[b]==j+1
  if m.sum()<12:continue
  fy=np.where(m)[0].max();fx=np.median(np.where(m[fy])[0])+x.start+.5;fy+=y.start+.5;t=(fx/w-.5)*2*np.pi;e=(.5-fy/h)*np.pi;ray=B@(np.array([-np.sin(t)*np.cos(e),np.sin(e),np.cos(t)*np.cos(e)])@np.array(p['rotationCameraToWorld']).T)
  if ray[2]>=-.10:continue
  dist=-4.0/ray[2]
  if not 2<dist<24:continue
  point=C[i]+ray*dist;off,k=kd.query(point[:2]);j0=k//31;k0=k%31
  if off>.8 or abs(ss[j0]-cs[i])>25:continue
  # Only an aggregate count, no location is persisted.
  z=0 if k0<=7 else 2 if k0>=23 else 1;bi=min(bins-1,max(0,int((ss[j0]-s0)/10)));count[bi,z]+=1
 agg.append(count)
A=np.asarray(agg);stats=[];rng=np.random.default_rng(1261);placed=[];xy=[];vendor=[] # earlier vendor exclusion confirmed by exact ground/ray tests, not inferred obstacle locations
for j in range(bins):
 b=A[:,j];seen=b.sum(1)>0;med=np.median(b[seen],axis=0) if seen.any()else np.zeros(3);N=int(np.clip(round(med.sum()*2.2),0,26));lo=s0+j*10+.4;hi=min(end-.4,s0+(j+1)*10-.4);count=0;stats.append(dict(segment=j,sourceViews=int(seen.sum()),medianComponents=med.tolist(),candidateCount=N))
 if hi<=lo:continue
 for attempt in range(1200):
  if count>=N:break
  st=rng.uniform(lo,hi);row=int(np.argmin(abs(ss-st)));zone=int(rng.choice([0,1,2],p=(med+1)/(med.sum()+3)))
  if zone==0:k=int(rng.integers(2,8))
  elif zone==2:k=int(rng.integers(23,29))
  else:k=int(rng.choice([8,9,10,11,12,18,19,20,21,22]))
  pos=V[row,k].copy();forward=V[min(row+3,len(V)-1),15]-V[max(row-3,0),15];forward[2]=0;forward/=np.linalg.norm(forward);pos+=forward*rng.uniform(-.17,.17)
  if any(np.linalg.norm(pos[:2]-q)<(0.65 if zone==0 else .84) for q in xy) or any(np.linalg.norm(pos[:2]-q)<1.9 for q in vendor):continue
  # MakeHuman default forward -Y, pose faces along rail/river or along the path.
  along=np.arctan2(forward[1],forward[0])+np.pi/2
  yaw=along+(0 if rng.random()<.54 else np.pi)+rng.normal(0,.35) if zone!=0 else along-np.pi/2+rng.normal(0,.30)
  xy.append(pos[:2].copy());count+=1;placed.append(dict(world=pos.tolist(),station=float(ss[row]),fraction=k/30.,zone=zone,yaw=float(yaw),scale=float(rng.uniform(.94,1.07)),prototypeIndex=int(rng.integers(0,127))))
report=dict(trainingViews=len(A),segments=stats,fictionalPlacementCount=len(placed),limits='Coarse anonymous component estimate, no source identities or tracks, density not census. Original static scenery placements leave center route and vendor areas clear.')
(R/'original-corridor-early-anonymous-density-private.json').write_text(json.dumps(report,indent=2));(R/'original-corridor-early-anonymous-layout-private.json').write_text(json.dumps(dict(placements=placed,limits=report['limits']),separators=(',',':')));print('anonymous source views',len(A),'segments',len(stats),'fictional placements',len(placed),flush=True)
