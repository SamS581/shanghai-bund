"""Source-matched distinct architectural corners and apertures.
Train six calibrated views, with two complete source panoramas reserved.
Compare free triangulation and bounded existing-wall relative depth; do not
move geometry from training-only fit."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];D=json.loads((R/'asia-club-training-camera-private.json').read_text())['0'];fr={int(k):np.array(v)for k,v in D['frame'].items()};K=np.array(D['K']);M=json.loads((R/'asia-club-wall0-landmark-marks-private.json').read_text());fits=json.loads((R/'asia-club-facade-tracks-private.json').read_text())['0'];N=np.array(fits['priorNormal']);off=fits['priorOffset']
def uv(i,xy):
 part='reserve'if i in (52,53)else'training';d=json.loads((R/f'asia-club-wall0-{part}{i}-detail-crop-private.json').read_text());x,y,X,Y=d['originalCrop'];w,h=d['previewSize'];return np.array(xy)*[(X-x)/w,(Y-y)/h]+[x,y]
def ray(i,p):
 v=np.r_[(p-K[:2,2])/K[0,0],1.]@fr[i];return v/np.linalg.norm(v)
def pro(i,p):
 v=(p-C[i])@fr[i].T;return v[:2]/v[2]*K[0,0]+K[:2,2]
def fit(obs,reg):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,p in obs.items():
  d=ray(i,p);m=np.eye(3)-np.outer(d,d);A+=m;b+=m@C[i]
 p=np.linalg.solve(A,b)
 def res(q):
  e=np.concatenate([pro(i,q)-p for i,p in obs.items()])
  if reg:e=np.r_[e,(q[[0,2]]@N-off)*2.]
  return e
 return least_squares(res,p,loss='soft_l1',f_scale=3).x
public={};private={}
for name,g in M.items():
 tr={int(i):uv(int(i),p)for i,p in g['train'].items()};te={int(i):uv(int(i),p)for i,p in g['test'].items()};p=fit(tr,False);v=fit(tr,True)
 def score(q):
  return {'trainingErrorPx':[float(np.linalg.norm(pro(i,q)-t))for i,t in tr.items()],'reserveErrorPx':[float(np.linalg.norm(pro(i,q)-t))for i,t in te.items()],'signedWallOffsetM':float(q[[0,2]]@N-off),'heightLocalM':float(q[1])}
 sf,sp=score(p),score(v)
 public[name]={'free':sf,'bounded':sp,'trainingViews':len(tr),'reserveViews':len(te)}
 private[name]={'freePoint':p.tolist(),'boundedPoint':v.tolist(),'train':{i:p.tolist()for i,p in tr.items()},'reserve':{i:p.tolist()for i,p in te.items()}}
 print(name,'free reserve',np.round(sf['reserveErrorPx'],2),'offset',round(sf['signedWallOffsetM'],2),'bounded reserve',np.round(sp['reserveErrorPx'],2),flush=True)
# Whole reserved overlays for independent visual identity checks.
for i in [52,53]:
 im=Image.open(R/f'asia-club-wall0-reserve{i}-private.jpg').convert('RGB');d=ImageDraw.Draw(im)
 for k,g in private.items():
  q=np.array(g['boundedPoint']);x,y=pro(i,q);a,b=g['reserve'][i] if i in g['reserve'] else g['reserve'][str(i)];d.ellipse((a-5,b-5,a+5,b+5),outline='yellow',width=2);d.line((x-5,y,x+5,y),fill='cyan',width=2);d.line((x,y-5,x,y+5),fill='cyan',width=2);d.line((a,b,x,y),fill='magenta',width=1)
 im.save(R/f'asia-club-wall0-landmarks-reserve{i}-private.jpg',quality=95)
(R/'asia-club-wall0-landmarks-public.json').write_text(json.dumps({'limits':'Manual distinctive source corners on native perspective crops, free and weak prior-plane bounded candidate. Separate reserve marks not optimized. Native pixels; exact depth remains uncertain.','landmarks':public},indent=2));(R/'asia-club-wall0-landmarks-private.json').write_text(json.dumps(private,indent=2))
