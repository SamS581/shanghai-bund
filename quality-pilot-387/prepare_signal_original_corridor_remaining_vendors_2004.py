"""Triangulate red umbrella apexes in training views only. Red connected-
component candidates are manually reviewed; estimated vendor dimensions and
bases are reconstruction, not recorded/surveyed people or stalls."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-remaining-rail-reference-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
select=json.load(open(R/'original-corridor-remaining-vendor-component-selection-private.json'))
D={reg:json.load(open(R/f'original-corridor-{reg}-refined-deck-private.json')) for reg in ('fifth','sixth')}
verts=np.concatenate([np.asarray(d['vertices']) for d in D.values()]);kd=cKDTree(verts[:,:2])
def solve(m):
 A=[];bb=[]
 for row,x,y in m:
  q=C[row];assert q['part']=='train';o=np.asarray(q['cameraLocalM']);d=np.asarray(q['cameraFrame']).T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.];d/=np.linalg.norm(d);N=np.eye(3)-np.outer(d,d);A.append(N);bb.append(N@o)
 a=np.linalg.lstsq(np.concatenate(A),np.concatenate(bb),rcond=None)[0]
 def project(w,row):
  q=C[row];v=np.asarray(q['cameraFrame'])@(w-np.asarray(q['cameraLocalM']));return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
 def fun(w):return np.concatenate([project(w,row)-[x,y]for row,x,y in m])
 w=least_squares(fun,a,loss='soft_l1',f_scale=3).x;return w,np.linalg.norm(np.asarray(fun(w)).reshape(-1,2),axis=1),project
out=[]
for ix,group in enumerate(select):
 m=[];widths=[]
 for row,j in group:
  im=np.array(Image.open(R/f'original-corridor-remaining-rail-{row}-train-source-private.jpg').convert('RGB'),float)/255;y,x=np.indices(im.shape[:2]);mask=(im[:,:,0]>.25)&(im[:,:,0]-im[:,:,1]>.22)&(im[:,:,0]-im[:,:,2]>.15)&(y>75)&(y<330);L,n=label(mask);a,b=np.where(L==j);h=a.max()-a.min();k=a<=a.min()+max(2,h*.2);m.append([row,float(np.mean(b[k])),float(a.min())]);widths.append(float(b.max()-b.min()+1))
 w,e,proj=solve(m);loo=[]
 for k,(row,x,y) in enumerate(m):
  p,_,pr=solve(m[:k]+m[k+1:]);loo.append(float(np.linalg.norm(pr(p,row)-[x,y])))
 wb=B@w;off,k=kd.query(wb[:2]);ground=verts[k,2];height=wb[2]-ground
 print(ix,'median/min/max',float(np.median(e)),float(min(e)),float(max(e)), 'loo',float(np.median(loo)),float(max(loo)),'ground delta',float(off),'height',float(height))
 if np.median(e)<7 and np.median(loo)<10 and off<.8 and 1.8<height<3.6:
  widthM=[]
  for (row,x,y),width in zip(m,widths):
   q=C[row];v=np.asarray(q['cameraFrame'])@(w-np.asarray(q['cameraLocalM']));widthM.append(float(width*v[2]/q['focalPx']))
  out.append(dict(apparentWidthM=float(np.median(widthM)),apex=wb.tolist(),base=[float(wb[0]),float(wb[1]),float(ground)],heightM=float(height),trainingRows=[a[0]for a in m],medianPx=float(np.median(e)),leaveOneMedianPx=float(np.median(loo)),crossTrackToDeckGridM=float(off),inferredDimensions=True))
(R/'original-corridor-remaining-vendor-fits-private.json').write_text(json.dumps(out,indent=2));print('accepted vendor shade locations',len(out))
