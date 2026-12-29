"""Estimate a conditional water elevation using long-baseline source contact
lines and two identifiable upper embankment features. Waterline is dynamic;
horizontal offset of the stone recess relative to water is unknown. Do not
infer exact surveyed tidal height. All private annotation data stays local."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');A=json.load(open(R/'original-corridor-waterline-source-marks-private.json'))
C={role:{q['row']:q for q in json.load(open(R/f'original-corridor-waterline-farbank-{role}-cameras-private.json'))}for role in ('train','holdout')};M={}
for role in C:
 marks={}
 for key,segments in A[role].items():
  i=int(key);assert C[role][i]['part']==role
  g=np.asarray(Image.open(R/f'original-corridor-waterline-farbank-{i}-{role}-source-private.jpg')).astype(float)@np.array([.2126,.7152,.0722]);points=[]
  for lo,hi in segments:
   for x in np.arange(lo+8,hi-8,12):
    prof=gaussian_filter1d(np.median(g[:,x-6:x+7],axis=1),1.2);grad=np.gradient(prof);p=np.argmax(grad[228:249])+228
    if grad[p]>=3.5:points.append([float(x),float(p),float(grad[p])])
  assert len(points)>=10;marks[i]=points
 M[role]=marks
def project(X,c):
 q=(X-np.array(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;return q[:2]/q[2]*c['focalPx']+c['principal']
def line(theta,D,H):
 n=np.array([np.cos(theta),0,np.sin(theta)]);v=np.array([-np.sin(theta),0,np.cos(theta)]);p=n*D+np.array([0,H,0]);return p,v
def projected(params,c):
 p,v=line(*params);a=project(p+v*300,c);b=project(p-v*300,c);l=np.cross([*a,1],[*b,1]);l/=np.linalg.norm(l[:2]);return l
def residual(params,role='train',used=None):
 Q=[]
 for i,m in M[role].items():
  if used is not None and i not in used:continue
  l=projected(params,C[role][i]);Q.extend(np.asarray(m)[:,:2]@l[:2]+l[2])
 return np.asarray(Q)
anchor=[]
for label in ('leftRecess','rightRecess'):
 marks={int(i):v for i,v in A[label].items()};assert set(marks)==set(C['train'])
 # Initialize from fixed training rays, no known surveyed coordinates.
 i=next(iter(marks));c=C['train'][i];r=np.r_[(np.asarray(marks[i])-c['principal'])/c['focalPx'],1.]@np.asarray(c['cameraFrame']);x=np.asarray(c['cameraLocalM'])+600*r
 fun=lambda X:np.concatenate([project(X,C['train'][i])-v for i,v in marks.items()])
 fit=least_squares(fun,x,loss='soft_l1',f_scale=3);anchor.append(dict(point=fit.x.tolist(),medianProjectionResidual=float(np.median(np.linalg.norm(fun(fit.x).reshape(-1,2),axis=1)))))
a,b=np.asarray([v['point']for v in anchor]);n=np.array([b[2]-a[2],a[0]-b[0]]);n/=np.linalg.norm(n);theta=float(np.arctan2(n[1],n[0]));D=float(n@a[[0,2]])
old=-10.44
fitH=lambda theta,D,used=None:float(least_squares(lambda p:residual([theta,D,p[0]],used=used),[-7.],loss='soft_l1',f_scale=2).x[0])
H=fitH(theta,D);P=[theta,D,H];B=[theta,D,old]
sensitivity=[dict(angleOffset=t,bankOffsetM=d,elevationM=fitH(theta+t,D+d))for t in (-.05,0.,.05)for d in (-15.,0.,15.)];loo=[fitH(theta,D,set(M['train'])-{i})for i in M['train']]
results={}
for role in ('train','holdout'):
 results[role]=[dict(row=i,points=len(m),oldMedianPx=float(np.median(np.abs(residual(B,role,{i})))),conditionalMedianPx=float(np.median(np.abs(residual(P,role,{i})))) )for i,m in M[role].items()]
 # The source point detector can hit alternating tide, image reflections or
 # occlusion. Robust per-view medians and heldout gates, no threshold tuning.
 print(role,results[role],flush=True)
q=results['holdout'];gate=all(v['conditionalMedianPx']<=2.5 and v['conditionalMedianPx']<v['oldMedianPx'] for v in q)
record=dict(anchor=anchor,bankLine=P,oldCacheDatumM=old,conditionalDatumM=H,sensitivity=sensitivity,leaveOneTrainingCameraDatumM=loo,sourcePoints={role:sum(map(len,m.values()))for role,m in M.items()},results=results,passHeldout=gate,limits='Conditional to approximate horizontal alignment from static wall recess and calibrated source poses, not exact tide survey. +/-15 m bank-depth and +/-0.05 rad direction sensitivity shown. No water mesh moved.')
(R/'original-corridor-waterline-anchored-datum-fit-private.json').write_text(json.dumps(record,indent=2));print('conditional datum',H,'sensitivity range',min(v['elevationM']for v in sensitivity),max(v['elevationM']for v in sensitivity),'LOO range',min(loo),max(loo),'gate',gate,flush=True)
sheet=Image.new('RGB',(1200,210*((len(q)+1)//2)),'#222');d=ImageDraw.Draw(sheet)
for j,v in enumerate(q):
 i=v['row'];im=Image.open(R/f'original-corridor-waterline-farbank-{i}-holdout-source-private.jpg').convert('RGB');draw=ImageDraw.Draw(im)
 for ps,color in ((B,'#ff4840'),(P,'#23ee6a')):
  l=projected(ps,C['holdout'][i]);draw.line([(x,-(l[0]*x+l[2])/l[1])for x in (0,1600)],fill=color,width=2)
 for x,y,_ in M['holdout'][i]:draw.ellipse((x-1,y-1,x+1,y+1),fill='yellow')
 x0=600*(j%2);y0=210*(j//2);sheet.paste(im.resize((600,180)),(x0,y0+20));d.text((x0+4,y0+2),f'{i} old {v["oldMedianPx"]:.1f}px | inferred {v["conditionalMedianPx"]:.1f}px',fill='white')
sheet.save(R/'original-corridor-waterline-anchored-datum-holdout-comparison-private.jpg',quality=95)
