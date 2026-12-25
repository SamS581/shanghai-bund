"""Triangulate three actual terrace lamp head centers from the frozen
training photos; retain independently reserved fourth image diagnostic."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-plaza-817');M={int(q['name'].split('-')[1]):q for q in json.load(open(p/'sources-private.json'))}
coords=[{3:[329.26,363.68],2:[255.96,370.57],1:[232.89,399.32]},
{3:[549.69,374.56],2:[478.56,384.12],1:[427.0,412.79]},
{3:[769.87,369.61],2:[659.85,381.54],1:[569.92,411.64]}]
def project(P,k):
 q=M[k];v=(P-np.array(q['C']))@np.array(q['R']).T;return v[:2]/v[2]*q['focalPx']+500
def fit(o):
 A=[];b=[];I=np.eye(3)
 for k,u in o.items():
  q=M[k];C=np.array(q['C']);r=np.array([(u[0]-500)/q['focalPx'],(u[1]-500)/q['focalPx'],1.])@np.array(q['R']);r/=np.linalg.norm(r);a=I-np.outer(r,r);A.append(a);b.append(a@C)
 P=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0];return least_squares(lambda P:np.concatenate([project(P,k)-u for k,u in o.items()]),P,loss='soft_l1',f_scale=2,max_nfev=250).x
rows=[]
for i,o in enumerate(coords):
 P=fit(o);err=[np.linalg.norm(project(P,k)-u) for k,u in o.items()];loo=[np.linalg.norm(project(fit({j:v for j,v in o.items() if j!=k}),k)-u) for k,u in o.items()];pred=project(P,0);reserve=None if i==0 else [403.51,421.84] if i==1 else [530.08,420.96]
 rows.append({'lamp':i,'worldM':P.tolist(),'fitMedianPx':float(np.median(err)),'looMedianPx':float(np.median(loo)),'reservedPrediction':pred.tolist(),'reservedObserved':reserve,'reservedErrorPx':float(np.linalg.norm(pred-reserve)) if reserve else None})
for r in rows:print(r)
(p/'lamps-825-private.json').write_text(json.dumps(rows,indent=2))
o=Image.new('RGB',(1600,420),'#18191e');draw=ImageDraw.Draw(o)
for i,k in enumerate([3,2,1,0]):
 im=Image.open(p/f'stair-{k}-private.jpg');d=ImageDraw.Draw(im)
 for q in rows:
  u,v=project(q['worldM'],k);d.ellipse((u-6,v-6,u+6,v+6),outline='lime',width=3)
 im=im.crop((0,300,1000,490)).resize((400,76));o.paste(im,(400*i,30));draw.text((400*i+5,8),f'View {k} '+('reserved' if k==0 else 'fit'),fill='white')
 for j,q in enumerate(rows):
  u,v=project(q['worldM'],k);box=(int(u-25),int(v-21),int(u+25),int(v+21)); im2=Image.open(p/f'stair-{k}-private.jpg');d2=ImageDraw.Draw(im2);d2.ellipse((u-3,v-3,u+3,v+3),outline='lime',width=1);im2=im2.crop(box).resize((120,100));o.paste(im2,(400*i+10+j*128,132))
o.save(p/'lamps-825-proof-private.jpg',quality=93)
