"""Frozen whole-photo holdout evaluation of train-fit width scales.
No refit using these images; conservative accept only improved mean and
median absolute exterior edge error."""
import json,cv2,ctypes,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from landmark_depth_proxies import mesh
cv2.setNumThreads(1);P,F=mesh();axes=np.array([[1446.49533333,462.26766667],[1607.05285714,347.28857143],[1453.86185185,271.00222222]])
dist=np.linalg.norm(P[:,None,[0,2]]-axes[None,:,:],axis=2);groups=np.argmin(dist,axis=1);use=dist.min(1)<110
m=json.load(open('three-towers-320/triangulated.json'));fit=json.load(open('three-tower-width-323/report.json'));poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2])
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
# Reuse the frozen actual edge extraction and projection functions exactly.
s=Path('fit_three_tower_silhouette_323.py').read_text();start=s.index('def project(');end=s.index('report=[];sheet=');exec(s[start:end])
out=Path('three-tower-width-323');report=[];grid=Image.new('RGB',(900,700),'#242424');draw=ImageDraw.Draw(grid)
for i,(key,H) in enumerate([('ShanghaiRoof',632),('SWFCroof',492)]):
 target=np.array(m[key]['worldM']);sel=use&(groups==i);V=P.copy();V[np.ix_(sel,[0,2])]+=target[[0,2]]-axes[i];V[sel,1]*=target[1]/H;tr=F[sel[F].all(1)]
 X=V.copy();X[np.ix_(sel,[0,2])]=target[[0,2]]+(V[np.ix_(sel,[0,2])]-target[[0,2]])*fit[i]['scale']
 E0=[];E1=[];counts=[]
 for j,k in enumerate([5,15,25]):
  q=poses[k];assert q['role']=='holdout';C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld'])
  with Image.open('full-originals/'+q['id']+'.jpg') as im:
   W,H0=im.size;v=(V[sel]-C)@Q;n=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(v[:,1]/n,-1,1))/np.pi)*H0-.5;cx=np.median(u);u=(u-cx+W/2)%W-W/2+cx;x0=int(u.min())-55;x1=int(u.max())+55;y0=max(0,int(y.min())-20);y1=min(H0,int(y.max())+10);xx=np.arange(x0,x1)%W;I=np.array(im.convert('RGB'))[y0:y1][:,xx].copy()
  r={'size':[W,H0],'crop':[x0,y0,x1,y1]};old=mask_for(V,tr,r,q,I.shape[:2]);new=mask_for(X,tr,r,q,I.shape[:2]);yy=np.where(old)[0];top=int(yy.min());obs=actual_edges(I.astype('f4'),old,top+10,top+(220 if i==0 else 35));e0=[];e1=[]
  for y,l,rr in obs:
   p=np.where(old[y])[0];v=np.where(new[y])[0]
   if len(p) and len(v):e0.extend([abs(p.min()-l),abs(p.max()-rr)]);e1.extend([abs(v.min()-l),abs(v.max()-rr)])
  E0+=e0;E1+=e1;counts.append(len(e0)//2)
  for mask,color in [(old,(255,65,65)),(new,(75,255,75))]:
   contours,_=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(I,contours,-1,color,1)
  for y,l,rr in obs:cv2.circle(I,(l,y),1,(0,150,255),-1);cv2.circle(I,(rr,y),1,(0,150,255),-1)
  tile=Image.fromarray(I);tile.thumbnail((145,640));x=i*450+j*150;grid.paste(tile,(x+2,45));draw.text((x+2,10),f'{key} {k}',fill='white');draw.text((x+2,26),f'rows {len(e0)//2}',fill='white')
 stats={'tower':key,'candidateScale':fit[i]['scale'],'wholePhotoHoldouts':3,'eligibleRows':sum(counts),'rowsPerView':counts,'baselineMeanPx':float(np.mean(E0)),'candidateMeanPx':float(np.mean(E1)),'baselineMedianPx':float(np.median(E0)),'candidateMedianPx':float(np.median(E1))}
 # Equal median, but mean improves modestly? accept only if >=3% mean
 # and median no regression. Frozen independent evaluation.
 stats['accepted']=bool(stats['candidateMeanPx']<.97*stats['baselineMeanPx'] and stats['candidateMedianPx']<=stats['baselineMedianPx']);report.append(stats)
(out/'holdout-report.json').write_text(json.dumps(report,indent=2));grid.save(out/'holdout-width-comparison.jpg',quality=92);print(json.dumps(report,indent=2))
