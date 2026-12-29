"""Source-only robust physically grounded far-bank lower stone footing.
The irregular upper wall/lawn edge failed an exploratory training fit, so
only the distinct lower dark-band top and water contact are considered.
All private source marks and windows are owner-only."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');A=json.load(open(R/'original-corridor-waterline-source-marks-private.json'));D=json.load(open(R/'original-corridor-waterline-anchored-datum-fit-private.json'));assert D['passHeldout'];C={role:{q['row']:q for q in json.load(open(R/f'original-corridor-waterline-farbank-{role}-cameras-private.json'))}for role in ('train','holdout')};theta,dist,H=D['bankLine'];n=np.array([np.cos(theta),0,np.sin(theta)]);v=np.array([-np.sin(theta),0,np.cos(theta)]);W={'train':A['train'],'holdout':json.load(open(R/'original-corridor-waterline-bank-footing-holdout-windows-private.json'))};M={}
for role in C:
 marks={}
 for key,segs in W[role].items():
  i=int(key);assert C[role][i]['part']==role;g=np.asarray(Image.open(R/f'original-corridor-waterline-farbank-{i}-{role}-source-private.jpg')).astype(float)@np.array([.2126,.7152,.0722]);pts=[]
  for lo,hi in segs:
   for x in np.arange(lo+8,hi-8,12):
    if role=='train'and A['leftRecess'][key][0]-12<=x<=A['rightRecess'][key][0]+12:continue
    p=gaussian_filter1d(np.median(g[:,x-6:x+7],axis=1),1.2);d=np.gradient(p);py=np.argmax(d[228:249])+228
    if d[py]<3.5:continue
    q=np.argmin(d[py-11:py-3])+py-11
    if d[q]<-3.5:pts.append([float(x),float(q),float(py),float(-d[q])])
  assert len(pts)>=8;marks[i]=pts
 M[role]=marks
def project(X,c):
 q=(X-np.asarray(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;return q[:2]/q[2]*c['focalPx']+c['principal']
def proline(z,c):
 p=n*dist+np.array([0,z,0]);a=project(p-v*250,c);b=project(p+v*250,c);k=np.cross([*a,1],[*b,1]);k/=np.linalg.norm(k[:2]);return k
def residual(z,role='train',used=None):
 q=[]
 for i,m in M[role].items():
  if used is not None and i not in used:continue
  l=proline(z,C[role][i]);q.extend(np.asarray(m)[:,:2]@l[:2]+l[2])
 return np.asarray(q)
# Fixed trained elevation follows independent bank line and base water height;
# no holdout samples fit any parameter. Source old upper edge no qualification.
h=float(least_squares(lambda z:residual(z[0]),[H+2.5],loss='soft_l1',f_scale=2).x[0]);assert .5<h-H<4.5
results={role:[dict(row=i,points=len(m),topMedianPx=float(np.median(abs(residual(h,role,{i})))))for i,m in M[role].items()]for role in C};gate=all(q['topMedianPx']<2.5 for q in results['holdout']);loo=[float(least_squares(lambda z:residual(z[0],used=set(M['train'])-{i}),[h],loss='soft_l1',f_scale=2).x[0])for i in M['train']]
# Determine actual longitudinal support by intersecting training water-contact
# rays with vertical source-constrained bank plane. Never fill unsupported
# extent; require at least three separate photos in local 3m neighborhoods.
hits={}
for i,m in M['train'].items():
 c=C['train'][i];o=np.asarray(c['cameraLocalM']);ray=np.c_[(np.asarray(m)[:,[0,2]]-c['principal'])/c['focalPx'],np.ones(len(m))]@np.asarray(c['cameraFrame']);t=(dist-n@o)/(ray@n);assert np.min(t)>20;k=(o+ray*t[:,None])@v;hits[i]=k.tolist()
mn=min(min(k)for k in hits.values());mx=max(max(k)for k in hits.values());grid=np.arange(np.ceil(mn),np.floor(mx)+1.,1.);counts=np.array([sum(np.min(abs(np.asarray(k)-x))<=3 for k in hits.values())for x in grid]);runs=[];on=False
for i,k in enumerate(counts):
 if k>=3 and not on:start=i;on=True
 if on and (k<3 or i==len(counts)-1):
  end=i-1 if k<3 else i;runs.append([float(grid[start]),float(grid[end])]);on=False
assert runs;span=max(runs,key=lambda z:z[1]-z[0]);rec=dict(bankLine=D['bankLine'],footingTopElevationM=h,footingVisibleHeightM=h-H,leaveOneTrainingCameraTopM=loo,results=results,passHeldout=gate,trainingSupportSpansM=runs,longestSupportedSpanM=span,supportPerMeter=counts.tolist(),supportGridStartM=float(grid[0]),minimumDistinctViews=3,sourceMarks=M,limits='Lower fixed dark stone strip only. Source contact dynamic and conditional bank plane, no survey. Unsupported upper wall, foliage and bank beyond verified spans omitted. No geometry/render selection.')
(R/'original-corridor-farbank-stone-footing-fit-private.json').write_text(json.dumps(rec,indent=2));print('edge top',h,'height',h-H,'LOO',min(loo),max(loo),'gate',gate,'supported length',span[1]-span[0],flush=True);print(results['holdout'],flush=True)
S=Image.new('RGB',(1200,210*((len(results['holdout'])+1)//2)),'#222');dr=ImageDraw.Draw(S)
for j,rec0 in enumerate(results['holdout']):
 i=rec0['row'];im=Image.open(R/f'original-corridor-waterline-farbank-{i}-holdout-source-private.jpg').convert('RGB');dr0=ImageDraw.Draw(im)
 for z,color in ((H,'#20caff'),(h,'#30ef70')):
  l=proline(z,C['holdout'][i]);dr0.line([(x,-(l[0]*x+l[2])/l[1])for x in (0,1600)],fill=color,width=2)
 for x,top,bottom,_ in M['holdout'][i]:dr0.ellipse((x-1,top-1,x+1,top+1),fill='yellow')
 x=600*(j%2);y=210*(j//2);S.paste(im.resize((600,180)),(x,y+20));dr.text((x+4,y+2),f'{i} top median {rec0["topMedianPx"]:.2f}px',fill='white')
S.save(R/'original-corridor-farbank-stone-footing-held-source-private.jpg',quality=95)
