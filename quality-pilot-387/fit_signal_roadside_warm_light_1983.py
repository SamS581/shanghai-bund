"""Manually associate conspicuous warm roadside light centers across actual
training panoramas. Local color/brightness centroid refinement and robust
triangulation; reject poor held-out alignment. Scenic lights only; no
claim to measured lumens or electrical hardware."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=q['C'],q['frame'],q['K']
groups={k:{z:{int(i):tuple(v)for i,v in m.items()}for z,m in d.items()}for k,d in json.load(open(O/'road-warm-light-manual-marks-private.json')).items()}
def proj(p,i):
 a=(p-C[i])@A.T
 return a[:2]/a[2]*K[0,0]+K[:2,2]
def refine(i,xy):
 im=np.asarray(Image.open(O/f'local-canopy-source{i}-private.jpg').convert('RGB'),float);x,y=np.array(xy)*4;r=14
 xx=np.arange(max(x-r,0),min(x+r+1,im.shape[1]));yy=np.arange(max(y-r,0),min(y+r+1,im.shape[0]));v=im[np.ix_(yy,xx)];Y=.2126*v[:,:,0]+.7152*v[:,:,1]+.0722*v[:,:,2]
 warm=np.maximum(v[:,:,0]-v[:,:,2]-22,0);bias=np.exp(-((xx[None,:]-x)**2+(yy[:,None]-y)**2)/130);w=np.maximum(Y-130,0)**2*warm*bias
 if w.sum()<100:return np.array([float(x),float(y)])
 return np.array([(w*xx[None,:]).sum()/w.sum(),(w*yy[:,None]).sum()/w.sum()])
def fit(V):
 M=np.zeros((3,3));t=np.zeros(3)
 for i,uv in V.items():
  d=np.array([(uv[0]-K[0,2])/K[0,0],(uv[1]-K[1,2])/K[1,1],1.])@A;d/=np.linalg.norm(d);m=np.eye(3)-np.outer(d,d);M+=m;t+=m@C[i]
 p=np.linalg.solve(M,t)
 return least_squares(lambda p:np.concatenate([proj(p,i)-uv for i,uv in V.items()]),p,loss='soft_l1',f_scale=4.).x
report={};private={}
for g,d in groups.items():
 tr={i:refine(i,xy)for i,xy in d['train'].items()};te={i:refine(i,xy)for i,xy in d['test'].items()};p=fit(tr);err={i:float(np.linalg.norm(proj(p,i)-a))for i,a in tr.items()};ev={i:float(np.linalg.norm(proj(p,i)-a))for i,a in te.items()}
 print(g,'p',p,'train',err,'test',ev,'predictions',{i:proj(p,i).round(1).tolist()for i in [62,63,64,65,66,67,68,69,70]})
 report[g]={'trainingViews':len(tr),'reserveViews':len(te),'trainingErrorsPx':err,'reserveErrorsPx':ev,'meanTrainingErrorPx':float(np.mean(list(err.values()))),'meanReserveErrorPx':float(np.mean(list(ev.values())))if ev else None};private[g]={'position':p.tolist(),'train':{i:a.tolist()for i,a in tr.items()},'reserve':{i:a.tolist()for i,a in te.items()}}
 for i in [62,63,64,65,66,67,68,69,70]:
  xy=proj(p,i);im=Image.open(O/f'local-canopy-source{i}-private.jpg').convert('RGB')
  if not (0<xy[0]<im.width and 0<xy[1]<im.height):continue
  a=np.floor(xy-35).astype(int);b=np.ceil(xy+36).astype(int);im=im.crop((*a,*b));draw=ImageDraw.Draw(im);x,y=xy-a;draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
  im.save(O/f'road-warm-{g}-{i}-private.jpg')
(O/'road-warm-light-fit-public.json').write_text(json.dumps({'limits':'Observed luminous points manually associated then local color centroid refined, exact photometry not measured. Unvalidated groups are trials only.','groups':report},indent=2));(O/'road-warm-light-fit-private.json').write_text(json.dumps(private,indent=2))
