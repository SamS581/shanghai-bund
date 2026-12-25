"""Training-only multiview roof feature patch matching at native crop detail.
Use the manual landmarks only as approximate search seeds; fit robust camera
rays and report residuals. Do not use whole-photo reserves in optimization."""
import json,cv2,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
cv2.setNumThreads(1);p=Path(__file__).resolve().parent/'north-context-1016';Q={q['name']:q for q in json.load(open(p/'views-1016-private.json'))};M=json.load(open(p/'roof-fit-1018-public.json'))['rows'];K=[k for k in Q if Q[k]['role']=='train'];images={k:np.array(Image.open(p/(k+'-private.png')).convert('RGB')) for k in K}
def feature(im):
 a=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f4')/255.;mu=cv2.GaussianBlur(a,(0,0),3.);sd=np.sqrt(np.maximum(cv2.GaussianBlur(a*a,(0,0),3.)-mu*mu,0)+.002);return np.clip((a-mu)/sd,-3,3)
F={k:feature(im) for k,im in images.items()}
def project(P,q):
 v=(np.asarray(P)-q['C'])@np.array(q['R']).T;return v[:2]/v[2]*q['F']+np.array(q['shape'][::-1])/2
def fit(obs,P0):
 f=lambda P:np.concatenate([project(P,Q[k])-uv for k,uv in obs]);s=least_squares(f,P0,loss='huber',f_scale=2.2,max_nfev=100);return s.x,np.linalg.norm(f(s.x).reshape(-1,2),axis=1)
def zdist(P,q):return ((P-q['C'])@np.array(q['R']).T)[2]
rows=[]
for m in M:
 P0=np.array(m['worldM']);obs=[]
 # Use one stable nearest or moderately near view as template; other
 # source crops have increasingly different lighting due capture time.
 ref='train--189';uv=np.array(m['trainingPoints'][ref],dtype='f4')
 # template offset center around corner, contains both sky and building.
 T=cv2.getRectSubPix(F[ref],(23,23),tuple(uv))
 obs=[(ref,uv)];scores={ref:1.}
 for k in K:
  if k==ref:continue
  scale=zdist(P0,Q[ref])/zdist(P0,Q[k]);size=max(11,int(round(23*scale))|1);t=cv2.resize(T,(size,size),interpolation=cv2.INTER_LINEAR)
  expected=np.array(m['trainingPoints'][k]);r=size//2+22;x,y=np.rint(expected).astype('i4');x0=max(0,x-r);x1=min(F[k].shape[1],x+r+1);y0=max(0,y-r);y1=min(F[k].shape[0],y+r+1)
  a=F[k][y0:y1,x0:x1];c=cv2.matchTemplate(a,t,cv2.TM_CCOEFF_NORMED);_,score,_,pos=cv2.minMaxLoc(c);pt=np.array([pos[0]+x0+size//2,pos[1]+y0+size//2],dtype='f4')
  if score<.42 or np.linalg.norm(pt-expected)>22:continue
  obs.append((k,pt));scores[k]=float(score)
 if len(obs)<4:continue
 P,e=fit(obs,P0);good=e<max(6,2.5*np.median(e))
 if good.sum()>=4:P,e=fit([o for o,g in zip(obs,good) if g],P);obs=[o for o,g in zip(obs,good) if g]
 rows.append({'landmark':m['landmark'],'worldM':P.tolist(),'initialWorldM':m['worldM'],'trainingMedianReprojectionPx':float(np.median(e)),'trainingMaxReprojectionPx':float(e.max()),'views':len(obs),'matches':{k:uv.tolist() for k,uv in obs},'scores':{k:scores[k] for k,uv in obs},'oldTrainingMedianReprojectionPx':m['trainingMedianReprojectionPx']});print(m['landmark'],len(obs),np.round(P,2),round(np.median(e),2),round(e.max(),2),flush=True)
(p/'roof-fit-1019-public.json').write_text(json.dumps({'rows':rows,'limits':'Native normalized feature patch matching with approximate scale from initial geometry, only training images, exact roof correspondences remain uncertain. Robust fit does not prove source identity or whole-photo accuracy.'},indent=2))
grid=Image.new('RGB',(1800,640*4));colors=['red','yellow','cyan','lime','magenta','orange','white'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
for i,k in enumerate(K):
 im=Image.fromarray(images[k]);d=ImageDraw.Draw(im)
 for j,q in enumerate(rows):
  if k not in q['matches']:continue
  x,y=q['matches'][k];u,v=project(q['worldM'],Q[k]);col=colors[j];d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2);d.line((x,y,u,v),fill=col,width=2);d.line((u-5,v,u+5,v),fill=col,width=2);d.line((u,v-5,u,v+5),fill=col,width=2)
 d.text((5,5),k+' circle matched / cross fitted',fill='white',font=font,stroke_width=2,stroke_fill='black');grid.paste(im,(900*(i%2),640*(i//2)))
grid.save(p/'roof-fit-1019-training-private.jpg',quality=91)
