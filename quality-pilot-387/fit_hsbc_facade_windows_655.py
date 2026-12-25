"""Triangulate the nearest flanking window axes from five independent native
training sources; estimate common upright facade plane and level spacing.
No holdout imagery used. Coordinates are manually selected native centers."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/hsbc-front-646');m={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};r=json.load(open(p/'portico-fit-647-private.json'));C=np.array(r['centerXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
# Four actual window centers. Flanking upper and middle opening only.
obs={135:[[575,743],[575,787],[855,726.5],[855,773]],160:[[573,739],[571.5,783.5],[884,731.5],[885,779]],190:[[591,731],[589.5,778],[884,740],[885.5,783]],220:[[633,726],[632.5,766.5],[851.5,741],[851,776.5]],250:[[663.5,724.5],[663.5,758],[821.5,738.5],[821.5,767]]}
def xyz(p):
 e,nL,nR,yU,yM=p;return np.array([[*(C+E*e+N*n)[:1],y,(C+E*e+N*n)[1]] for n in [nL,nR] for y in [yU,yM]])
def project(x,k):
 q=m[k];R=np.array(q['rotationWorldToCamera']);cam=np.array(q['cameraWorldM']);K=np.array(q['intrinsicsNormalized']);P=(x-cam)@R.T;return (P[:,:2]/P[:,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
def fit(ks):
 def err(x):return np.concatenate([(project(xyz(x),k)-np.array(obs[k])).ravel() for k in ks])
 return least_squares(err,[0,-14,14,15,10],bounds=([-6,-22,5,9,3],[5,-5,22,23,15]),loss='soft_l1',f_scale=2).x
# Image left is north-positive N? Try both manually constrained assignments.
try:
 f=fit(list(obs))
except Exception:raise
# If ordering reversed, swap observations and fit. Choose least projected error.
def err(p,ks):return np.concatenate([np.linalg.norm(project(xyz(p),k)-np.array(obs[k]),axis=1) for k in ks])
orig=obs.copy();f0=f;e0=np.median(err(f,list(obs)));obs={k:[v[2],v[3],v[0],v[1]] for k,v in orig.items()};f1=fit(list(obs));e1=np.median(err(f1,list(obs)))
if e0<e1:obs=orig;f=f0
else:f=f1
errs=err(f,list(obs));loo=[]
for k in obs:
 q=fit([j for j in obs if j!=k]);loo.extend(err(q,[k]).tolist())
X=xyz(f);result={'normalOffsetM':float(f[0]),'flankCentersAlongM':f[1:3].tolist(),'upperWindowCenterY':float(f[3]),'middleWindowCenterY':float(f[4]),'windowRowSpacingM':float(f[3]-f[4]),'worldM':X.tolist(),'medianFitPx':float(np.median(errs)),'medianLOOPx':float(np.median(loo)),'p90LOOPx':float(np.percentile(loo,90)),'observations':obs,'limits':'Training-only approximate window center planes, not exact front masonry or glass recess. Five cameras, 20 feature observations.'}
(p/'facade-window-fit-655-private.json').write_text(json.dumps(result,indent=2));print(result)
# actual source crop and overlay only; no generated photo
out=Image.new('RGB',(1000,550),'#202020');dr=ImageDraw.Draw(out)
for i,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);uv=project(X,k)
 for j,(u,v) in enumerate(zip(obs[k],uv)):
  d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=1);d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=1);d.line((*u,*v),fill='yellow',width=1)
 im=im.crop((min(q[0] for q in obs[k])-20,690,max(q[0] for q in obs[k])+20,810));im.thumbnail((330,250));xx=(i%3)*333;yy=(i//3)*275;out.paste(im,(xx,yy+20));dr.text((xx+5,yy+3),f'Train camera {k}',fill='white')
out.save(p/'window-fit-655-overlay-private.jpg',quality=94)
