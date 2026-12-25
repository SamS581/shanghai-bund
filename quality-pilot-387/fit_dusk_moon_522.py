"""Detect a consistent real dusk sky highlight direction across training photos.
No heldout sky pixels used. A small angular light disc is only proposed if the
same direction is corroborated across multiple source photos."""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
cv2.setNumThreads(2)
p=Path('quality-pilot-387/skyline-local-519');m=json.load(open(p/'manifest-private.json'));allpts=[];names=[]
for k,q in m['sources'].items():
 A=np.array(Image.open(p/(k+'-rgba.png')).convert('RGBA'));H,W=A.shape[:2];f=W/(2*math.tan(math.radians(95)/2));cy=.77*H;g=cv2.cvtColor(A[:,:,:3],cv2.COLOR_RGB2GRAY).astype('f4')
 bg=cv2.GaussianBlur(g,(0,0),6);hi=g-bg;Y,X=np.mgrid[:H,:W];mask=(A[...,3]<8)&(Y<.53*H)&(Y>12)&(X>12)&(X<W-13)&(hi>12)&(g>170)
 n,labels,stats,centr=cv2.connectedComponentsWithStats(mask.astype('u1'),8);points=[]
 for j in range(1,n):
  x,y,w,h,area=stats[j]
  if not (3<=area<=180 and w<=18 and h<=18):continue
  xx,yy=centr[j];r=np.array([1.,(cy-yy-.5)/f,(xx+.5-W/2)/f]);r/=np.linalg.norm(r)
  pts={'source':k,'ray':r.tolist(),'xy':[float(xx),float(yy)],'pixels':int(area),'peakGray':float(g[labels==j].max()),'meanRgb':A[labels==j,:3].mean(0).tolist()};points.append(pts);allpts.append(pts)
 print(k,len(points),points[:3],flush=True)
if len(allpts)<4:raise RuntimeError('not enough sky highlights')
R=np.array([q['ray'] for q in allpts]);tree=cKDTree(R);clusters=[tree.query_ball_point(r,.006) for r in R];idx=max(clusters,key=lambda inds:len(set(allpts[i]['source'] for i in inds)));rows=[allpts[i] for i in idx];N=len({q['source'] for q in rows});direction=R[idx].mean(0);direction/=np.linalg.norm(direction);err=np.degrees(np.arccos(np.clip(R[idx]@direction,-1,1)))
report={'uniqueTrainingPhotos':N,'candidateCount':len(allpts),'angularMedianErrorDegrees':float(np.median(err)),'angularMaxErrorDegrees':float(err.max()),'medianObservedPixels':float(np.median([q['pixels'] for q in rows])),'medianPeakGray':float(np.median([q['peakGray'] for q in rows])),'directionWorld':direction.tolist(),'selected':N>=6 and np.median(err)<.2,'limits':'Observed small bright point in dusk sky; angular disc appearance estimated, not calibrated astronomical radiance. Independent render required.'}
(p.parent/'dusk-moon-522-report.json').write_text(json.dumps(report,indent=2));print(report)
