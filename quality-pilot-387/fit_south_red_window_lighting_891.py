"""Measure mode-specific visible window brightness from actual training
panoramas at the existing modeled arch centers. The material weights are
capture-era appearance only, not exact future night occupancy. No holdout."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
d=Path('quality-pilot-387/south-red-facade-864');r=json.load(open(d/'manual-865-public.json'));C0=np.array(r['lowerWindowPlaneCenterXZ']);E=np.array(r['eastNormalXZ']);T=np.array(r['alongAxisXZ']);scale=r['horizontalDistanceBetweenWindowCentersM']/750
def u(x):return (x-765)*scale
def h(y):return 1.645-(y-575)*scale
def X(e,t,y):
 q=C0+e*E+t*T;return np.array([q[0],y,q[1]])
pts=[]
for lev,(yb,yt) in enumerate([(655,468),(432,280)]):
 lo=h(yb)+.32;hi=h(yt)-.68
 for i,x in enumerate([390,465,630,800,970,1140,1200]):
  pts.append({'object':f'868 recessed level {lev} window {i} arched glass','level':lev,'X':X(-.030,u(x),(lo+hi)/2).tolist()})
lower=-3.40
for i,(x,w) in enumerate([(390,140),(630,106),(975,106),(1200,140)]):
 pts.append({'object':f'868 ground {i} arched glass','level':-1,'X':X(1.297,u(x),(lower+.15+h(705))/2).tolist()})
P=np.array([r['X'] for r in pts]);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];rows=[]
for z in [218,237,251,260,269,279]:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));cam=np.array(q['cameraLocalM']);Y=(P-cam)@np.array(q['rotationCameraToWorld']);D=np.linalg.norm(Y,axis=1);lon=np.mod(np.arctan2(Y[:,0],-Y[:,2])/(2*np.pi),1);lat=.5-np.arcsin(Y[:,1]/D)/np.pi
 im=np.array(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));hh,ww=im.shape[:2];lab=np.array(Image.open(Path('capture/train')/(q['id']+'-labels.png')));sem=lab[np.clip((lat*lab.shape[0]).astype(int),0,lab.shape[0]-1),(lon*lab.shape[1]).astype(int)%lab.shape[1]]
 for i,(u0,v0) in enumerate(zip(lon,lat)):
  a=int(u0*ww)%ww;b=int(v0*hh);pix=im[max(0,b-3):b+4,max(0,a-3):a+4];col=np.median(pix.reshape(-1,3),axis=0)/255
  if sem[i] not in (2,6,7):continue
  pts[i].setdefault('measurements',[]).append({'trainStation':float(cam[2]),'rgb':col.tolist(),'luma':float(col@np.array([.2126,.7152,.0722]))})
for a in pts:
 q=a.get('measurements',[]); bright=[b for b in q if b['luma']>.48 and b['rgb'][0]>b['rgb'][2]*1.08]
 # A single bright measurement may be a light streak, require at least three 
 # independent training views before luminous window selection.
 a['validViews']=len(q);a['brightWarmViews']=len(bright);a['medianLuma']=float(np.median([v['luma'] for v in q])) if q else None
 a['emissionWeight']=float(np.clip((np.median([v['luma'] for v in bright])-.43)*1.05,.10,.48)) if len(bright)>=3 and len(bright)>=len(q)*.45 else 0.
 # Upper/base glass only gets light if strongly observed; use source count.
 if a['level']!=0 and a['brightWarmViews']<4:a['emissionWeight']=0.
rep={'trainingStations':6,'mode':'2026 native capture dusk','windowCount':len(pts),'litWindowCount':sum(q['emissionWeight']>0 for q in pts),'windows':pts,'limits':'Samples are projected into inferred modeled glazed centers, source material classifications may be noisy. Distinct warm lights survive multi-view threshold; other areas stay dark. No holdout pixels used; actual scene test needed.'}
(d/'window-lighting-891-private.json').write_text(json.dumps(rep,indent=2));(d/'window-lighting-891-public.json').write_text(json.dumps({k:v for k,v in rep.items() if k!='windows'}|{'perLevelLit':{str(i):sum(q['level']==i and q['emissionWeight']>0 for q in pts) for i in [-1,0,1]}},indent=2));print([(q['object'],q['validViews'],q['brightWarmViews'],q['medianLuma'],q['emissionWeight']) for q in pts])
