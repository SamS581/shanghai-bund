"""Recover distinctive illuminated lamp shade centers beyond the walk from
calibrated original training crops. Detect local warm/neutral bright blobs,
triangulate across >=3 cameras, and reject repeated/ambiguous candidates
outside the actual mapped bank vicinity. No precise unseen fixtures inferred."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter,label,center_of_mass
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'endpoint-map-1039';src=p/'longitudinal-far-hires-1003';M=json.load(open(d/'endpoint-map-1039-public.json'));poses=[x for x in json.load(open('capture/poses.json'))['poses'] if x['role']=='train']
W,H=1280,640;F=W/(2*np.tan(np.deg2rad(49)))
def blobs(I):
 A=np.asarray(I,dtype='f4')/255;L=A@np.array([.2126,.7152,.0722]);g=L-gaussian_filter(L,3.2);mask=(L>.74)&(A[:,:,0]>.75)&(A[:,:,1]>.67)&(g>.075)
 # Only near-horizon lamp-height strip; avoid bright sky / river reflections.
 mask[:290]=0;mask[405:]=0
 cc,n=label(mask);ids=np.arange(1,n+1);sz=np.bincount(cc.ravel())[1:];ids=ids[(sz>=2)&(sz<=1250)]
 cent=center_of_mass(np.maximum(g,.001),cc,ids);return np.array([[x,y] for y,x in cent if np.isfinite(x)],dtype='f4')
def project(P,q):
 v=(np.atleast_2d(P)-q['C'])@q['R'].T;uv=v[:,:2]/np.maximum(v[:,2,None],.001)*q['F']+np.array([q['W'],q['H']])/2;return uv,v[:,2]
def fit(obs,seed):
 def fun(w):return np.concatenate([project(w,q)[0][0]-uv for q,uv in obs])
 sol=least_squares(fun,seed,loss='soft_l1',f_scale=1.5,max_nfev=50)
 e=np.linalg.norm(fun(sol.x).reshape(-1,2),axis=1);return sol.x,e
records=[];proofs={}
for direction,stations in [('north',[-185,-150,-100,-55,-20]),('south',[100,150,190,235,285])]:
 sgn=-1 if direction=='north' else 1;fw=np.array([.42,.065,sgn*.905]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);V=[]
 for z in stations:
  q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));I=Image.open(src/(direction+'-'+q['id']+'-crop-private.jpg')).convert('RGB');B=blobs(I)
  V.append({'C':np.asarray(q['cameraLocalM']),'R':R,'F':F,'W':W,'H':H,'name':f'train-{q["cameraLocalM"][2]:.2f}','I':I,'blobs':B,'tree':cKDTree(B)})
 # Actual map bank and near-terminal known shade height constrain candidate region.
 st=sorted([q for q in M['visualOnlyStations'] if q['direction']==direction],key=lambda q:q['stationM']);z0=np.array([x['stationM'] for x in st]);x0=np.array([x['mappedWaterEdgeX'] for x in st]);z=np.arange(z0[0]+1,z0[-1],.75);x=np.interp(z,z0,x0);off=-6.4 if direction=='north' else 1.8
 X,Z,Y=np.meshgrid(np.arange(-4,4.1,.6),z,np.arange(.4,3.01,.25),indexing='ij');P=np.stack([np.interp(Z,z,x)+off+X,Y,Z],-1).reshape(-1,3)
 idxs=[];errs=[]
 for q in V:
  uv,dep=project(P,q);e,ii=q['tree'].query(uv);e=np.where((dep>7)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=290)&(uv[:,1]<405),e,1.e4);idxs.append(ii);errs.append(e)
 err=np.stack(errs);indices=np.stack(idxs);cnt=(err<3.5).sum(0);score=np.sort(err,axis=0)[:3].mean(0);candidate=np.flatnonzero((cnt>=3)&(score<2.6));candidate=sorted(candidate,key=lambda k:(-cnt[k],score[k]))
 # Unique camera feature tracks first; then geometric robust triangulation.
 used=set();fits=[]
 for k in candidate[:8000]:
  signature=tuple((i,int(indices[i,k])) for i in range(len(V)) if err[i,k]<3.5)
  if signature in used:continue
  used.add(signature);obs=[(V[i],V[i]['blobs'][j]) for i,j in signature]
  if np.ptp([q['C'][2] for q,_ in obs])<70:continue
  w,e=fit(obs,P[k]);g=e<3.0
  if g.sum()<3:continue
  if not g.all():obs=[o for o,m in zip(obs,g) if m];w,e=fit(obs,w)
  xmap=float(np.interp(w[2],z0,x0));ifvalid=(z0.min()+.5<=w[2]<=z0.max()-.5 and .2<=w[1]<=3.3 and abs(w[0]-xmap-off)<=5)
  if not ifvalid or np.median(e)>1.6 or e.max()>3.0:continue
  fits.append({'worldM':w.tolist(),'viewCount':len(obs),'cameraBaselineM':float(np.ptp([q['C'][2] for q,_ in obs])),'medianReprojectionPx':float(np.median(e)),'maxReprojectionPx':float(e.max()),'mapBankX':xmap,'offsetFromBankM':float(w[0]-xmap),'observations':{q['name']:uv.tolist() for q,uv in obs}})
 # Keep only independent, spatially separated tracks; never claim exact count.
 kept=[]
 for r in sorted(fits,key=lambda r:(-r['viewCount'],r['medianReprojectionPx'],-r['cameraBaselineM'])):
  if any(abs(r['worldM'][2]-a['worldM'][2])<5.5 for a in kept):continue
  kept.append(r)
 kept.sort(key=lambda a:a['worldM'][2]);records.extend({'heading':direction,**r} for r in kept)
 print(direction,'detections',[len(q['blobs']) for q in V],'unique signatures',len(used),'fits',len(fits),'kept',len(kept),flush=True)
 for q in V:proofs[direction,q['name']]=q
# Overlay actual training views with triangulated projected centers and
# matched detections for manual identity review.
grid=Image.new('RGB',(W*2,H*3));font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
for i,(direction,z) in enumerate([('north',-185),('north',-150),('north',-100),('south',190),('south',235),('south',285)]):
 q=min([q for (h,n),q in proofs.items() if h==direction],key=lambda q:abs(q['C'][2]-z));I=q['I'].copy();dr=ImageDraw.Draw(I)
 for j,r in enumerate(records):
  if r['heading']!=direction:continue
  uv,depth=project(r['worldM'],q);u,v=uv[0]
  if not(0<=u<W and 0<=v<H and depth[0]>0):continue
  dr.ellipse((u-6,v-6,u+6,v+6),outline='#00ffff',width=2);dr.text((u+7,v-13),str(j),font=font,fill='#00ffff',stroke_width=1,stroke_fill='black')
  if q['name'] in r['observations']:
   a,b=r['observations'][q['name']];dr.line((u,v,a,b),fill='yellow',width=2);dr.ellipse((a-2,b-2,a+2,b+2),outline='yellow',width=1)
 dr.text((6,6),f'{direction} {q["name"]} | cyan triangulated / yellow matched warm light',font=font,fill='white',stroke_width=2,stroke_fill='black');grid.paste(I,(W*(i%2),H*(i//2)))
grid.save(d/'endpoint-lamps-1042-proof-private.jpg',quality=92)
(d/'endpoint-lamps-1042-public.json').write_text(json.dumps({'candidates':records,'limits':'Training-only bright blob multiview ray triangulation. Repeated lamps and other light sources can be confused; manual shape/identity and independent reserve validation required. No actual scene fixtures added.'},indent=2));print('total',len(records))
