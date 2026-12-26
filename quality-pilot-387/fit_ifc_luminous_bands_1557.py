"""Fit actual horizontal luminous stripe heights in 2026 training
photographs on published-height mapped IFC surfaces. Peak heights
estimated from robust multi-view row intensity. Completely reserved
photos used only for a subsequent structure comparison."""
import cv2,numpy as np,json,math,time
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from functools import lru_cache
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ifc-luminous-bands-1557';D.mkdir(exist_ok=True);a=json.load(open(P/'ifc-night-facades-1556/ifc-night-1556-public.json'));R0=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));rc=np.array([945.974,-50.304]);files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')};C0=[q for q in R0 if q['sequence']=='r2KyS04ZVvRltxAJsOonIe' and q['role']=='train-candidate' and q['id'] in files and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-rc)-58.75)<4.25];C=np.array([[q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]for q in C0],'f4');R=np.array([q['rotationCameraToWorld']for q in C0],'f4');cv2.setNumThreads(2)
@lru_cache(maxsize=6)
def im(i):return cv2.imread(str(files[C0[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2).astype('f4')/255.
def sample(P0,i):
 q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);I=im(i);h,w=I.shape[:2];x=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-6),-1,1))/np.pi)*h-.5).astype('f4');return cv2.remap(I,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
out=[];profiles=[]
for t in [0,1]:
 rows=[];colorRows=[];ys=np.arange(18.,a['towers'][t]['knownHeightM']-4.,.20)+a['faces'][0]['bottomY']
 for z in a['faces']:
  if z['tower']!=t or z['sourceViews']<3:continue
  p=np.array(z['startXZ']);b=np.array(z['endXZ']);e=b-p;L=np.linalg.norm(e);n=np.array([e[1],-e[0]])/L;mid=(p+b)*.5;v=C[:,[0,2]]-mid;dist=np.linalg.norm(v,axis=1);inc=v@n/dist;rank=np.where(inc>.25,np.maximum(inc,0)**1.5/dist,0);idx=[]
  for i in np.argsort(rank)[::-1]:
   if rank[i]<=0:break
   if any(np.linalg.norm(C[i]-C[j])<12 for j in idx):continue
   idx.append(int(i))
   if len(idx)>=6:break
  if len(idx)<3:continue
  xz=p+np.linspace(.12,.88,48)[:,None]*e;pp=np.stack(np.broadcast_arrays(xz[None,:,0],ys[:,None],xz[None,:,1]),-1).astype('f4')
  for i in idx:
   ar=sample(pp,i)[:,:,::-1];lum=ar@np.array([.2126,.7152,.0722]);q=np.quantile(lum,.7,axis=1);q=gaussian_filter1d(q,.9);profile=q-gaussian_filter1d(q,9.);rows.append(profile);colorRows.append(np.median(ar,axis=1))
 M=np.asarray(rows);m=np.median(M,axis=0);score=np.mean((M>np.quantile(M,.70,axis=1)[:,None]),axis=0);v=m+.06*score;peaks,_=find_peaks(v,distance=int(2.7/.2),prominence=.012)
 # Keep peaks corroborated by at least ~1/3 of independent face-view
 # profiles at ±0.6m; peak heights and interval are candidate geometry.
 hits=[];colors=np.array(colorRows)
 for ii in peaks:
  agree=np.mean(np.max(M[:,max(0,ii-3):ii+4],axis=1)>.024)
  if agree<.42:continue
  co=np.median(colors[:,ii,:],axis=0);hits.append({'heightAboveGradeM':float(ys[ii]-a['faces'][0]['bottomY']),'profileAgreement':float(agree),'medianSRGB':co.tolist(),'prominence':float(v[ii])})
 dif=np.diff([h['heightAboveGradeM']for h in hits]);out.append({'tower':t,'independentFaceViewProfiles':len(M),'bands':hits,'bandCount':len(hits),'medianBandSpacingM':float(np.median(dif))if len(dif)else None});profiles.append((ys,M,m,v,peaks))
rep={'towers':out,'sampleVerticalPitchM':.2,'trainingOnly':True,'limits':'Horizontal emission candidates estimated from actual 2026 night image intensity sampled on mapped vertical envelope. Not every floor line is distinct; source camera and envelope imperfections shift peaks. No independent heldout evaluation yet; no actual physical photometry.'}
(D/'ifc-bands-1557-public.json').write_text(json.dumps(rep,indent=2));print([(q['tower'],q['independentFaceViewProfiles'],q['bandCount'],q['medianBandSpacingM'])for q in out],flush=True)
# Actual inferred line pattern compared with reserved photograph later.
