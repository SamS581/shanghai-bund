"""Fit actual missing rear building roof silhouette from training views only.
Use independently reserved 292/305 camera observations, not the whole-photo
evaluation holdouts. No synthetic texture inference at this step."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.optimize import least_squares
d=Path('quality-pilot-387/hsbc-south-flank-903')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
guess={244:[510,179],256:[415,174],268:[333,172],280:[278,168],292:[213,165],305:[190,164]}
def project(k,X):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
def ray(k,u):
 q=M[k];v=np.array(q['rotationWorldToCamera']).T@np.r_[(u-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def line(P):
 a=np.polyfit(P[:,0],P[:,1],1);return least_squares(lambda l:np.polyval(l,P[:,0])-P[:,1],a,loss='soft_l1',f_scale=1).x
obs={};evidence={}
for k,(x,y) in guess.items():
 im=np.asarray(Image.open(d/f'view-{k}.jpg').convert('RGB'));gray=im.mean(-1);pts=[]
 for u in range(x-65,x+80):
  rr=gray[y-20:y+60,u];ii=np.flatnonzero(rr<150)
  if len(ii):pts.append((u,ii[0]+y-20))
 P=np.array(pts);left=P[(P[:,0]<x-12)&(P[:,0]>x-62)];right=P[(P[:,0]>x+12)&(P[:,0]<x+74)]
 if min(len(left),len(right))<25:continue
 l,r=line(left),line(right)
 if l[0]>-.10 or r[0]<-.08:continue
 xx=(r[1]-l[1])/(l[0]-r[0]);yy=np.polyval(l,xx)
 obs[k]=np.array([xx,yy]);evidence[k]={'cornerPx':[float(xx),float(yy)],'leftSlope':float(l[0]),'rightSlope':float(r[0]),'edgeSamples':len(P)}
train=[k for k in obs if k not in [292,305]];assert len(train)>=3,obs
A=np.zeros((3,3));b=np.zeros(3)
for k in train:
 C,v=ray(k,obs[k]);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@C
X=np.linalg.lstsq(A,b,rcond=None)[0];X=least_squares(lambda X:np.concatenate([project(k,X)-obs[k] for k in train]),X,loss='soft_l1',f_scale=2).x
err={k:float(np.linalg.norm(project(k,X)-u)) for k,u in obs.items()}
rep={'worldRoofCornerM':X.tolist(),'trainingCameras':train,'trainingMedianPx':float(np.median([err[k] for k in train])),'reservePx':{str(k):err[k] for k in obs if k not in train},'roofSilhouetteEvidence':evidence,'limits':'Unidentified rear mid-rise behind HSBC. Measured roof silhouette, not whole building; identification and footprint comparison still required.'}
(d/'rear-tower-928-public.json').write_text(json.dumps(rep,indent=2));print(rep)
panel=Image.new('RGB',(1080,810),'#222222');g=ImageDraw.Draw(panel)
for i,k in enumerate(obs):
 im=Image.open(d/f'view-{k}.jpg');dr=ImageDraw.Draw(im);u=obs[k];v=project(k,X);dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-5,v[1]-5,v[0]+5,v[1]+5),outline='lime',width=2);dr.line((*u,*v),fill='white')
 x,y=i%3*360,i//3*405;im=im.crop((int(u[0]-110),int(u[1]-30),int(u[0]+110),int(u[1]+200))).resize((360,376));panel.paste(im,(x,y+28));g.text((x+6,y+5),f'{k}: {"reserved" if k not in train else "train"}, {err[k]:.2f}px',fill='white')
panel.save(d/'rear-tower-928-proof-private.jpg',quality=94)
