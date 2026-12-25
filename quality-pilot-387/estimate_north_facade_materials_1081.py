"""Infer repeating floor/bay pitch and palette from qualified 1076 native
face atlases. Estimate only where actual periodic evidence supports it;
otherwise use explicitly generic architectural defaults. No reserve data."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.signal import find_peaks
p=Path(__file__).resolve().parent/'north-context-1016'/'geometry-audit-1061'/'clean-facades-1076';d=p/'style-1081';d.mkdir(exist_ok=True);r=json.load(open(p/'report-1076-private.json'));F=[f for f in r['faces'] if f['qualified']];rows=[];styles=[]
def corr(lum,mask,scale,axis,rangeM):
 # Smooth only within valid regions; remove facade-scale illumination trend.
 g=cv2.GaussianBlur(lum*mask,(0,0),max(2.,scale*2.8));w=cv2.GaussianBlur(mask.astype('f4'),(0,0),max(2.,scale*2.8));h=(lum-g/np.maximum(w,1e-4))*mask
 if axis==1:h=h.T;mask=mask.T
 score=[];n=[]
 for lag in range(1,min(h.shape[0]-1,int(scale*(rangeM[1]+1.5)))+1):
  a=h[:-lag];b=h[lag:];v=mask[:-lag]&mask[lag:];N=int(v.sum());n.append(N)
  z=float(np.dot(a[v],b[v])/max(np.sqrt(np.dot(a[v],a[v])*np.dot(b[v],b[v])),1e-10)) if N>=220 else -1.;score.append(z)
 if len(score)<3:return None
 A=np.array(score);peaks=find_peaks(A,prominence=.035)[0];cand=[i for i in peaks if rangeM[0]<=(i+1)/scale<=rangeM[1] and A[i]>.085 and n[i]>=500]
 if not cand:return None
 best=max(cand,key=lambda i:A[i]);return {'pitchM':float((best+1)/scale),'score':float(A[best]),'pairPixels':n[best]}
for f in F:
 rgb=np.asarray(Image.open(p/f['texture']).convert('RGBA'),dtype='f4')/255.;im=rgb[...,:3];mask=rgb[...,3]>.9;H,W=mask.shape;lum=im@np.array([.2126,.7152,.0722]);x=corr(lum.astype('f4'),mask,W/f['sizeM'][0],1,(1.75,7.5));y=corr(lum.astype('f4'),mask,H/f['sizeM'][1],0,(2.5,5.8));pix=im[mask];l=lum[mask];low=np.median(pix[l<=np.quantile(l,.25)],0);mid=np.median(pix[(l>=np.quantile(l,.35))&(l<=np.quantile(l,.7))],0);high=np.median(pix[l>=np.quantile(l,.88)],0);rows.append({'objectId':f['objectId'],'face':f['face'],'validColorPixels':int(mask.sum()),'horizontal':x,'vertical':y,'darkRGB':low.tolist(),'midtoneRGB':mid.tolist(),'brightRGB':high.tolist(),'brightRelativeFraction':float((l>max(.58,np.median(l)+.18)).mean())})
for id in sorted(set(f['objectId'] for f in F)):
 fs=[x for x in rows if x['objectId']==id];weights=np.array([x['validColorPixels'] for x in fs],dtype='f8');weights/=weights.sum()
 def combine(axis,default):
  a=[x[axis] for x in fs if x[axis] and x[axis]['score']>.12];
  if not a:return {'pitchM':default,'method':'inferred default','supportFaces':0}
  # Consensus across faces; isolated strong native period is provisional only.
  best=max(a,key=lambda x:sum(y['pairPixels']*y['score'] for y in a if abs(y['pitchM']-x['pitchM'])<.65));support=[y for y in a if abs(y['pitchM']-best['pitchM'])<.65];strong=len(support)>=2 or best['score']>.26 and best['pairPixels']>3000
  if not strong:return {'pitchM':default,'method':'inferred default; weak source period','supportFaces':len(support)}
  w=np.array([q['pairPixels']*q['score'] for q in support]);pitch=float(np.average([q['pitchM'] for q in support],weights=w));return {'pitchM':pitch,'method':'source periodicity candidate','supportFaces':len(support),'maxCorrelation':max(q['score'] for q in support)}
 mix=lambda k:np.sum(np.asarray([x[k] for x in fs])*weights[:,None],0).tolist()
 styles.append({'objectId':id,'object':next(f['object'] for f in F if f['objectId']==id),'sourceFaceCount':len(fs),'horizontal':combine('horizontal',3.4),'vertical':combine('vertical',3.6),'darkRGB':mix('darkRGB'),'midtoneRGB':mix('midtoneRGB'),'brightRGB':mix('brightRGB'),'relativeBrightFraction':float(np.dot(weights,[x['brightRelativeFraction'] for x in fs]))})
summary={'faces':rows,'styles':styles,'sourceHorizontalCandidates':sum(q['horizontal']['method']=='source periodicity candidate' for q in styles),'sourceVerticalCandidates':sum(q['vertical']['method']=='source periodicity candidate' for q in styles),'limits':'Masked autocorrelation on training-only native rectified facade appearance. Periodicity candidates not measured architectural dimensions; low-confidence periods use generic defaults. Dusk palette includes lighting, not true diffuse albedo.'};(d/'style-1081-private.json').write_text(json.dumps(summary,indent=2));(d/'style-1081-public.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='faces'},indent=2));print([(q['objectId'],q['horizontal'],q['vertical'],q['relativeBrightFraction']) for q in styles],flush=True)
