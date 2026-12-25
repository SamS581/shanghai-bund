"""Fit conservative inferred solid building mass to actual residual
silhouettes; test candidate projected additions against all five training
views, not heldout. Reject floating/implausible masses instead of promoting
fragmented stereo. Actual unseen sides explicitly estimated."""
import numpy as np,cv2,json,itertools
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');d=p/'gap-volumes-424';out=p/'gap-volumes-425';out.mkdir(exist_ok=True);sources=[]
for s in json.load(open(p/'physical-sources-413-east/manifest.json'))['sources']:
 if s['mode']!='dusk':continue
 I=np.load(p/'physical-sources-413-east'/(s['key']+'-visibility.npz'))['objectId'];h,w=I.shape;A=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((w,h),Image.Resampling.BOX))[...,3]>150
 sources.append((s,I>0,A))
def corners(r,ws,hs,shift):
 m=np.array(r['centerXZ']);t=np.array(r['tangentXZ']);n=np.array(r['normalXZ']);a,b=r['alongRangeM'];lo,hi=r['normalRangeM'];mid=(a+b)/2;a=mid+(a-mid)*ws+shift;b=mid+(b-mid)*ws+shift
 # Reduce width overfit; preserve front location and conservative depth.
 ring=np.array([m+t*x+n*z for x,z in [(a,lo),(b,lo),(b,hi),(a,hi)]])
 y=[-3.4,r['heightM']*hs]
 return np.array([[x,h,z] for h in y for x,z in ring]),ring,y[1]
def score(P):
 metrics=[]
 for s,I,A in sources:
  cam=(P-np.asarray(s['cameraWorldM']))@np.asarray(s['rotationWorldToCamera']).T;K=np.asarray(s['intrinsicsNormalized'])
  if cam[:,2].min()<1:continue
  uv=(cam[:,:2]/cam[:,2,None]*K[:2]+K[2:])*[I.shape[1],I.shape[0]];xy=np.rint(uv).astype('i4');poly=cv2.convexHull(xy);M=np.zeros_like(I,'u1');cv2.fillConvexPoly(M,poly,1);add=M.astype(bool)&~I;N=int(add.sum())
  if N<8:continue
  frac=float((A&add).sum()/N);metrics.append({'key':s['key'],'addedPixels':N,'actualBuildingMaskFraction':frac})
 if len(metrics)<3:return -1,metrics
 f=np.array([q['actualBuildingMaskFraction'] for q in metrics]);n=np.array([q['addedPixels'] for q in metrics]);val=float(np.average(f,weights=np.sqrt(n)))-.3*max(0,.70-f.min())+.012*np.log1p(n.sum());return val,metrics
rows=[];bad=[]
for r in json.load(open(d/'candidate-report.json'))['candidates']:
 best=(-1,None,None,None,None)
 for ws,hs,shift in itertools.product([.6,.8,1.,1.2],[.80,.90,1.,1.08],[ -9.,0.,9.]):
  P,ring,h=corners(r,ws,hs,shift);v,met=score(P)
  if v>best[0]:best=(v,ring,h,met,[ws,hs,shift])
 v,ring,h,met,tun=best
 if ring is None:continue
 f=[q['actualBuildingMaskFraction'] for q in met];n=[q['addedPixels'] for q in met];q={'id':r['id'],'ring':ring.tolist(),'heightM':float(h),'fitPoints':r['fitPoints'],'reservedPoints':r['reservedPoints'],'sourceChecks':met,'medianMaskFraction':float(np.median(f)),'minimumMaskFraction':float(min(f)),'totalAddedPixels':sum(n),'fitParams':tun,'limits':'Estimated simple opaque mass, actual depth-cluster and source silhouette guided, inferred depth/side/base. No exact surveyed building identity.'}
 # Strong conservative silhouette fit with >3 independent actual source masks.
 if np.median(f)>.78 and min(f)>.56 and sum(n)>120:rows.append(q)
 else:bad.append(q)
 print('volume',q['id'],q['medianMaskFraction'],q['minimumMaskFraction'],q['totalAddedPixels'],'accepted',q in rows,flush=True)
rep={'accepted':rows,'rejected':bad,'limits':'Training source silhouette validation only, no true independent rendered view proof. Opaque volume from measured depth-supported residuals, not a precise building model.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
