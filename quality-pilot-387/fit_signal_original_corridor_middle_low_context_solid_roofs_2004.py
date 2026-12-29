"""Training-only long-baseline physically coherent rectangular roof silhouette
fits, then completely withheld photograph checks, source appearance not exact
survey. Uncertain depth/ground closure remain separate geometry gates."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');marks=json.load(open(R/'original-corridor-middle-low-context-roof-marks-private.json'));C={role:{q['row']:q for q in json.load(open(R/f'original-corridor-middle-low-context-{role}-cameras-private.json'))}for role in ('train','holdout')}
def project(P,c):
 q=(P-np.asarray(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;return q[:,:2]/q[:,2:3]*c['focalPx']+c['principal']
def corners(p):
 x,z,h,w,d,a=p;u=np.array([np.cos(a),0,np.sin(a)])*w/2;v=np.array([-np.sin(a),0,np.cos(a)])*d/2;ctr=np.array([x,h,z]);return np.array([ctr+u+v,ctr-u+v,ctr-u-v,ctr+u-v])
def visible(p,c):
 V=project(corners(p),c);return V[[np.argmin(V[:,0]),np.argmax(V[:,0])]]
def res(p,M):
 Q=np.concatenate([(visible(p,C['train'][i])-v).ravel()for i,v in M.items()])
 return np.r_[Q,.02*(p[4]-30.)] # weak inferred depth prior, not a survey
out=[]
for name in ('A','B'):
 M={int(i):v for i,v in marks[name]['train'].items()};H={int(i):v for i,v in marks[name]['holdout'].items()};assert len(M)>=5 and len(H)>=3 and all(C['train'][i]['part']=='train'for i in M)and all(C['holdout'][i]['part']=='holdout'for i in H)
 i=next(iter(M));c=C['train'][i];o=np.asarray(c['cameraLocalM']);r=np.c_[(np.array(M[i])-c['principal'])/c['focalPx'],np.ones(2)]@np.asarray(c['cameraFrame']);x=o+r*2500.;ctr=x.mean(0);best=None
 for a in np.linspace(-np.pi,np.pi,10):
  p0=[ctr[0],ctr[2],ctr[1],55.,30.,a];lo=[ctr[0]-1200,ctr[2]-1200,50.,15.,10.,-np.pi];hi=[ctr[0]+1200,ctr[2]+1200,450.,130.,100.,np.pi];fit=least_squares(res,np.clip(p0,lo,hi),args=(M,),bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=250)
  if best is None or fit.cost<best.cost:best=fit
 p=best.x;err=np.array([np.linalg.norm(visible(p,C['train'][i])-v,axis=1)for i,v in M.items()]);he=[dict(row=i,cornerErrorPx=np.linalg.norm(visible(p,C['holdout'][i])-v,axis=1).tolist())for i,v in H.items()];qual=bool(np.median(err)<=6. and np.quantile(err,.9)<=12. and all(np.median(q['cornerErrorPx'])<=6. for q in he))
 rec=dict(name=name,parameters=p.tolist(),roofCornersSourceWorld=corners(p).tolist(),trainingMedianPx=float(np.median(err)),trainingP90Px=float(np.quantile(err,.9)),heldout=he,passHeldoutRoof=qual,inferredDepthPriorM=30.,limits='Observed long-baseline angular roof silhouette, rectangular roof orientation/depth inferred; actual lower facade, bottom and ground closure not yet verified.')
 out.append(rec);print(name,rec['trainingMedianPx'],rec['trainingP90Px'],qual,he,flush=True)
 S=Image.new('RGB',(1200,300*((len(H)+1)//2)),'#222');dr=ImageDraw.Draw(S)
 for j,(i,m)in enumerate(H.items()):
  im=Image.open(R/f'original-corridor-middle-low-context-{i}-holdout-source-private.jpg').convert('RGB');d0=ImageDraw.Draw(im);pred=visible(p,C['holdout'][i]);d0.line([tuple(x)for x in pred],fill='#20ef70',width=3);d0.line([tuple(x)for x in m],fill='#ffdc30',width=3);x=(j%2)*600;y=(j//2)*300;S.paste(im.resize((600,277)),(x,y+20));dr.text((x+4,y+2),f'{name} {i} green predicted yellow observed',fill='white')
 S.save(R/f'original-corridor-middle-low-context-{name}-roof-holdout-private.jpg',quality=94)
(R/'original-corridor-middle-low-context-roof-fit-private.json').write_text(json.dumps(out,indent=2))
