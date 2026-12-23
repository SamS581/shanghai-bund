"""Recover static river-edge fixture positions from independently swept pole
samples, then fit actual luminous centers from multiple training panoramas.
No held-out photos enter the fit; only geometry-based centroid validation."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.cluster.hierarchy import fclusterdata
from scipy.optimize import least_squares
from prepare_mapillary_pilot import project
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('ground',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
poses=json.load(open(a.prepared/'poses.json'))['poses'];train=[q for q in poses if q['role']=='train'];held=[q for q in poses if q['role']=='holdout']
plane=json.load(open(a.ground/'ground.json'))['planeYXZ'];pa,pb,pc=plane
def gy(x,z):return pa*x+pb*z+pc
P=[];source=[]
for j,q in enumerate(train):
 d=np.load(a.fine/(q['id']+'-fine.npz'));v=d['world'];h=v[...,1]-gy(v[...,0],v[...,2]);ok=d['valid']&(d['lab']==5)&(v[...,0]>7)&(v[...,0]<19)&(v[...,2]>-66)&(v[...,2]<-14)&(h>1.4)&(h<5.3)
 P.extend(v[ok]);source.extend([j]*ok.sum())
P=np.array(P);source=np.array(source);labels=fclusterdata(P[:,[0,2]],t=.8,criterion='distance',method='single');seeds=[]
for k in np.unique(labels):
 m=labels==k
 if m.sum()<50 or len(set(source[m]))<3:continue
 med=np.median(P[m],axis=0);seeds.append((med[0],med[2],int(m.sum()),len(set(source[m]))))
seeds.sort(key=lambda q:-q[1])
# Last fixture predicted by the repeat spacing; must validate independently
# from >=3 actual bright shade observations before becoming a fitted fixture.
if len(seeds)>=3:
 x,z=seeds[-1][:2];dx=np.median(np.diff([q[0] for q in seeds]));dz=np.median(np.diff([q[1] for q in seeds]));seeds.append((x+dx,z+dz,0,0))
def pix(P,q):return np.array(project((np.array(P)-np.array(q['cameraLocalM']))@np.array(q['rotationCameraToWorld']),3840,1920))
def obs(q,seed):
 x,y,z=seed;C=np.array(q['cameraLocalM']);distance=np.linalg.norm(C-seed)
 if distance>24 or distance<3:return None
 u,v=pix(seed,q);im=cv2.imread(str(a.prepared/(q['id']+'-rgb.webp')));rad=int(np.clip(350/distance,19,58));cx=int(round(float(u)));cy=int(round(float(v)))
 if cx-rad<0 or cx+rad>=3840 or cy-rad<0 or cy+rad>=1920:return None
 crop=im[cy-rad:cy+rad+1,cx-rad:cx+rad+1];b,g,r=cv2.split(crop)
 bright=np.uint8((r>210)&(g>202)&(b>163));num,labels,stats,cent=cv2.connectedComponentsWithStats(bright,8)
 choices=[]
 for k in range(1,num):
  x0,y0,w,h,n=stats[k];mx,my=cent[k];err=np.hypot(mx-rad,my-rad)
  if n>=9 and n<=2500 and .28<h/max(w,1)<3.0 and err<rad*.72:choices.append((err-.075*np.sqrt(n),k))
 if not choices:return None
 _,k=min(choices);x0,y0,w,h,n=stats[k];mx,my=cent[k];uv=np.array([cx-rad+mx,cy-rad+my]);return {'id':q['id'],'pixel':uv,'widthPx':int(w),'heightPx':int(h),'distance':float(distance)}
fixtures=[]
for x,z,count,n in seeds:
 seed=np.array([x,gy(x,z)+4.0,z]);oo=[(q,obs(q,seed)) for q in train];oo=[(q,o) for q,o in oo if o is not None]
 if len(oo)<3:continue
 def res(P,obs):return np.concatenate([pix(P,q)-o['pixel'] for q,o in obs])
 fit=least_squares(lambda P:res(P,oo),seed,bounds=(seed-[1.6,.8,1.6],seed+[1.6,.8,1.6]),loss='soft_l1',f_scale=2.0)
 good=[(q,o) for q,o in oo if np.linalg.norm(pix(fit.x,q)-o['pixel'])<6]
 if len(good)<3:continue
 fit=least_squares(lambda P:res(P,good),fit.x,loss='soft_l1',f_scale=1.5);P0=fit.x;errs=[float(np.linalg.norm(pix(P0,q)-o['pixel'])) for q,o in good]
 widths=[o['widthPx']*np.linalg.norm(P0-np.array(q['cameraLocalM']))*2*np.pi/3840 for q,o in good]
 heights=[o['heightPx']*np.linalg.norm(P0-np.array(q['cameraLocalM']))*np.pi/1920 for q,o in good]
 independent=[(q,obs(q,P0)) for q in held];independent=[(q,o) for q,o in independent if o]
 validation=[{'id':q['id'],'reprojectionPxAt3840':float(np.linalg.norm(pix(P0,q)-o['pixel']))} for q,o in independent]
 fixtures.append({'centerWorldM':P0.tolist(),'heightAboveFittedGroundM':float(P0[1]-gy(P0[0],P0[2])),'diameterEstimateM':float(np.median(widths)),'luminousHeightEstimateM':float(np.median(heights)),'poleSeedSamples':count,'poleSeedViews':n,'fitViews':len(good),'medianReprojectionPxAt3840':float(np.median(errs)),'holdoutCentroids':validation})
report={'source':'andreymaznyak / Mapillary 2026 CC BY-SA 4.0; training depth samples and image-derived shade centroids','fixtures':fixtures,'limits':'Only lamp positions and luminous bounds fitted; pole, pier and railing cross section are photo-informed modeled geometry. Height datum not surveyed. Bright centroid extraction approximate. Holdout centroids used only for evaluation.'}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
