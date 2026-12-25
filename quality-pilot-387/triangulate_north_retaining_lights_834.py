"""Multi-view triangulate actual rectangular stair-retaining-wall
luminaires. Fit three source camera centers and reserve fourth for
prediction. All photographs are frozen training cameras, no holdout."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-plaza-814');o=Path('quality-pilot-387/north-stair-surfaces-832');M={int(q['name'].split('-')[1]):q for q in json.load(open(p/'sources-private.json'))}
coords=[
 {0:[804.47,569.78],1:[849.01,595.73],2:[835.85,631.93],3:[746.45,668.76]},
 {0:[696.42,546.10],1:[716.29,559.01],2:[699.42,575.13],3:[647.09,590.20]},
 {0:[618.59,528.88],1:[626.77,533.87],2:[619.99,541.89],3:[593.01,556.30]}]
def project(P,k):
 q=M[k];v=(P-np.array(q['C']))@np.array(q['R']).T;return v[:2]/v[2]*q['focalPx']+500
def fit(o):
 A=[];b=[];I=np.eye(3)
 for k,u in o.items():
  q=M[k];C=np.array(q['C']);r=np.array([(u[0]-500)/q['focalPx'],(u[1]-500)/q['focalPx'],1.])@np.array(q['R']);r/=np.linalg.norm(r);a=I-np.outer(r,r);A.append(a);b.append(a@C)
 P=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0];return least_squares(lambda P:np.concatenate([project(P,k)-u for k,u in o.items()]),P,loss='soft_l1',f_scale=1.5,max_nfev=250).x
rows=[]
for i,allq in enumerate(coords):
 reserved=0 if i<2 else 1;obs={k:u for k,u in allq.items() if k!=reserved}
 P=fit(obs);err=[np.linalg.norm(project(P,k)-u) for k,u in obs.items()];loo=[np.linalg.norm(project(fit({j:v for j,v in obs.items() if j!=k}),k)-u) for k,u in obs.items()];pred=project(P,reserved);rerr=np.linalg.norm(pred-allq[reserved]);selected=rerr<5 and np.median(err)<2.5
 rows.append({'lamp':i,'worldM':P.tolist(),'fitMedianPx':float(np.median(err)),'looMedianPx':float(np.median(loo)),'reservedView':reserved,'reservedPrediction':pred.tolist(),'reservedObserved':allq[reserved],'reservedErrorPx':float(rerr),'selected':bool(selected)})
for r in rows:print(r)
(o/'wall-lamps-834-private.json').write_text(json.dumps(rows,indent=2))
img=Image.new('RGB',(1600,420),'#18191e');draw=ImageDraw.Draw(img)
for i,k in enumerate([3,2,1,0]):
 im=Image.open(p/f'stair-{k}-private.jpg');d=ImageDraw.Draw(im)
 for q in rows:
  u,v=project(q['worldM'],k);d.ellipse((u-6,v-6,u+6,v+6),outline='lime' if q['selected'] else 'red',width=3)
 im=im.resize((400,400));img.paste(im,(400*i,10));draw.text((400*i+5,400),f'View {k}',fill='white')
img.save(o/'wall-lamps-834-proof-private.jpg',quality=93)
