"""Re-establish independent camera landmark registration from the exact selected
scene after workspace reset. The target proxy facade pixels never calibrate
these cameras. Datum uses only predeclared training photographs."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import label
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'proxy-anchor-geometry-audit-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
magnolia=next(x for x in D if x['name']=='solid north context 442978949');roof=np.asarray(magnolia['topVertices'])@B;assert len(roof)>=4
clock=np.asarray(next(x for x in D if x['name']=='landmark 178407318 part 617 luminous dial south')['bounds']).mean(0)@B
def proj(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]
A=[];E=[]
for i,q in cs.items():
 if i in (50,54,64,84):continue
 im=np.asarray(Image.open(R/f"{q['prefix']}-{q['part']}{i}-private.jpg").convert('RGB')).astype(float);uv=proj(i,roof);p=np.array([(uv[:,0].min()+uv[:,0].max())*.5,uv[:,1].min()])
 ax0=max(0,int(p[0]-75));ax1=min(1500,int(p[0]+75));mm=(im[:160,:,0]<180)&((im[:160,:,0]-im[:160,:,2])<36);env=np.array([next((y for y in range(10,155)if mm[y:y+5,x].sum()>=4),160)for x in range(ax0,ax1)])
 if len(env)<10:continue
 z=env.min();xs=np.where(env<z+7)[0]+ax0
 if not 10<len(xs)<85 or z>155:continue
 obs=np.array([(xs.min()+xs.max())*.5,z]);A.append(dict(row=i,part=q['part'],raw=(obs-p).tolist(),roofPrediction=p.tolist(),roofObserved=obs.tolist()))
train=np.array([q['raw']for q in A if q['part']=='training']);assert len(train)>=8;datum=np.median(train,axis=0);off={q['row']:np.array(q['raw'])-datum for q in A}
for i,q in cs.items():
 if i not in off:continue
 im=np.asarray(Image.open(R/f'{q["prefix"]}-{q["part"]}{i}-private.jpg').convert('RGB')).astype(float)/255;pred=proj(i,clock)+off[i];M=proj(i,roof)+off[i];xm=float((M[:,0].min()+M[:,0].max())*.5)
 x0=max(0,int(pred[0]-29));x1=min(1500,int(pred[0]+30));y0=max(0,int(pred[1]-31));y1=min(600,int(pred[1]+24));a=im[y0:y1,x0:x1];ys,xs=np.meshgrid(np.arange(y0,y1),np.arange(x0,x1),indexing='ij')
 warm=(a[:,:,0]>.72)&(a[:,:,1]>.62)&((a[:,:,1]-a[:,:,2])>.085)&((a[:,:,0]-a[:,:,1])<.24);lab,n=label(warm);cands=[]
 for k in range(1,n+1):
  m=lab==k
  if not 30<=m.sum()<=350:continue
  p=np.array([xs[m].mean(),ys[m].mean()]);e=np.ptp(np.c_[xs[m],ys[m]],axis=0)+1
  if not .62<e[0]/e[1]<1.60 or max(e)>27 or abs(p[1]-pred[1])>20:continue
  dist=np.linalg.norm(p-pred);cands.append((float(m.sum())/(1+dist*.035),p,int(m.sum())))
 if not cands:continue
 _,obs,N=max(cands,key=lambda t:t[0]);res=obs-pred;E.append(dict(row=i,part=q['part'],predicted=pred.tolist(),observed=obs.tolist(),residual=res.tolist(),magnoliaX=xm,area=N))
train=np.array([q['residual']for q in E if q['part']=='training']);assert len(train)>=5;d2=np.median(train,axis=0);sol={}
for q in E:
 dx,dy=np.array(q['residual'])-d2;xm=q['magnoliaX'];xc=q['predicted'][0];L=xm-xc
 if abs(L)<300 or abs(dx)>0.025*abs(L) or abs(dy)>0.025*abs(L):continue
 sol[q['row']]=dict(xMagnolia=xm,xClock=xc,relativeDx=float(dx),relativeDy=float(dy))
print('independent landmark registration',len(off),'Magnolia and',len(sol),'dual views; training support',sum(cs[i]['part']=='training'for i in sol),flush=True);assert sum(cs[i]['part']=='training'for i in sol)>=6
(R/'northern-west-extended-roof-tracks-private.json').write_text(json.dumps(dict(independentAnchorOffsets={i:v.tolist()for i,v in off.items()},anchorTrainingDatum=datum.tolist(),limits='Recovered independent Magnolia anchor from selected physical mesh; no target proxy data used.'),indent=2))
(R/'west-dual-anchor-differential-private.json').write_text(json.dumps(dict(corrections=sol,trainingClockDatum=d2.tolist(),limits='Independent roof and clock registration from new read-only audit; source target not used.'),indent=2))
(R/'proxy-two-anchor-camera-audit-private.json').write_text(json.dumps(dict(roof=A,clock=E),indent=2))
