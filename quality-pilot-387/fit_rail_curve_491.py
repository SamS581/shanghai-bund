"""Fit a local rail crest from three source traces in known camera poses.
No reserved source contributes to geometry. Compare projected withheld line,
with unsupported area explicitly excluded."""
import numpy as np,json
from pathlib import Path
p=Path('quality-pilot-387/rail-crops-490');case={q['label']:q for q in json.load(open(p/'cases-private.json'))}
# Top metal silhouette, manually read from three distinct training images.
tr={
'90.46-train':[[445,434],[468,431],[487,426],[500,419],[520,407],[537,396],[574,385],[603,381],[624,379],[669,382],[701,388],[729,395],[749,399]],
'95.45-train':[[166,428],[190,428],[213,424],[236,419],[254,411],[275,403],[294,397],[333,390],[360,386],[382,385],[404,385],[469,390],[500,397],[533,400],[560,400]],
'97.44-train':[[42,417],[76,420],[103,419],[122,414],[142,408],[161,401],[183,396],[224,390],[248,386],[272,384],[296,383],[315,383],[386,387],[405,392],[428,396],[456,398],[480,399]],
}
held=np.array([[310,438],[336,437],[350,432],[367,426],[384,414],[401,404],[420,395],[451,386],[480,382],[510,380],[575,382],[600,385],[630,390],[659,396]])
def rays(k,uv):
 q=case[k];uv=np.asarray(uv);r=np.column_stack(((uv+.5-384)/q['focalPx'],np.ones(len(uv))))@np.asarray(q['RworldToCamera']);return np.asarray(q['C']),r
def intersect(k,uv,y):
 C,r=rays(k,uv);return C+(y-C[1])/r[:,1,None]*r
def proj(k,P):
 q=case[k];v=(np.asarray(P)-q['C'])@np.asarray(q['RworldToCamera']).T;return v[:,:2]/v[:,2:]*q['focalPx']+383.5
def sample(y):
 spl=[]
 for k,uv in tr.items():
  a=intersect(k,uv,y);a=a[np.argsort(a[:,2])];spl.append(a)
 zmin=max(a[:,2].min() for a in spl);zmax=min(a[:,2].max() for a in spl)
 z=np.arange(zmin,zmax,.12)
 x=np.stack([np.interp(z,a[:,2],a[:,0]) for a in spl])
 return z,x,spl
scores=[]
for y in np.arange(-1.02,-.48,.01):
 z,x,_=sample(y);score=np.median(np.ptp(x,axis=0));scores.append((score,y))
score,y=min(scores);z,x,spl=sample(y);med=np.median(x,axis=0);spread=np.ptp(x,axis=0)
# Keep continuous supporting region with strongest cross-view agreement, do not extend past source interval.
good=spread<.23;z=z[good];med=med[good];P=np.column_stack((med,np.full(len(z),y),z));pr=proj('92.93-holdout',P);pr=pr[np.argsort(pr[:,0])]
vis=(held[:,0]>=pr[0,0])&(held[:,0]<=pr[-1,0]);pix=np.abs(np.interp(held[vis,0],pr[:,0],pr[:,1])-held[vis,1])
report={'trainTopY':float(y),'trainMedianCrossViewSpreadM':float(score),'supportedMeters':float(z[-1]-z[0]),'count':len(P),'heldCount':int(vis.sum()),'heldVerticalResidualPx':pix.tolist(),'heldMedianPx':float(np.median(pix)),'curveWorldM':P.tolist(),'heldProjectedPx':pr.tolist()}
(p/'curve-fit-private.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['curveWorldM','heldProjectedPx']})
