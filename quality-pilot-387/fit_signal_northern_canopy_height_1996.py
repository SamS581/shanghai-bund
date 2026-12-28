"""Conservative per-tree crown compression fitted only on predeclared source
training contours. Keep root and low trunk unchanged; vertically transform
connected branches and leaves consistently. Reject trials that fail reserve
render validation; geometric fit is not survey truth."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=q['C'],q['A'],q['K'];T=np.load(R/'northern-inferred-tree-geometry-private.npz');M=json.loads((R/'northern-canopy-training-contours-private.json').read_text());crop=np.array(M['previewCropXYXY']);size=np.array(M['previewSize']);rng=np.random.default_rng(1996)
views={}
for i in q['rows']:
 i=int(i);assert i not in [52,53];im=cv2.imread(str(R/f'northern-canopy-training{i}-private.jpg'))[...,::-1].astype(np.float32)/255
 mark=np.array(M['contours'][str(i)]);mark=mark*((crop[2:]-crop[:2])/size)+crop[:2];views[i]=(im,mark)
def counts(P):
 conflict=np.zeros(len(P),int);allowed=np.zeros(len(P),int);tested=np.zeros(len(P),int)
 for i,(im,m) in views.items():
  d=(P-C[i])@A.T;uv=d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2];x,y=uv.T;valid=(d[:,2]>1)&(x>=m[0,0])&(x<=m[-1,0])&(y>=0)&(y<im.shape[0]);top=np.interp(x,m[:,0],m[:,1]);pix=im[np.clip(np.rint(y).astype('int'),0,im.shape[0]-1),np.clip(np.rint(x).astype('int'),0,im.shape[1]-1)];lum=pix@np.array([.2126,.7152,.0722])
  # Conservative 12 native pixels of clearance above traced real foliage;
  # require bright architecture/sky rather than a dark ambiguous region.
  conflict+=valid&(y<top-12)&(lum>.23)
  tested+=valid
  allowed+=valid&(y>top+10)&(y<top+150)&(lum<.38)
 return {'multiConflictFrac':float(np.mean(conflict>=2)),'threeConflictFrac':float(np.mean(conflict>=3)),'anyConflictFrac':float(np.mean(conflict>=1)),'supportedDarkFrac':float(np.mean(allowed>=2)),'visibleFrac':float(np.mean(tested>=2))}
private={};public={}
for key in T.files:
 if not key.endswith('_leaves'):continue
 P=T[key];P=P[rng.choice(len(P),min(35000,len(P)),replace=False)].copy();anchor=float(np.percentile(P[:,1],5));res={}
 for scale in (1.,.95,.9,.85,.8,.75,.70,.65,.60,.55,.50):
  V=P.copy();V[:,1]=np.minimum(V[:,1],anchor)+np.maximum(V[:,1]-anchor,0)*scale;res[str(scale)]=counts(V)
 old=res['1.0'];chosen=1.
 # Require strong absolute support conflict, then minimal compression giving
 # >50% lower multi-view conflicts without over-reducing dark support.
 if old['multiConflictFrac']>.035:
  for scale in (.95,.9,.85,.8,.75,.70,.65,.60,.55,.50):
   a=res[str(scale)]
   if a['multiConflictFrac']<=old['multiConflictFrac']*.5 and a['supportedDarkFrac']>=old['supportedDarkFrac']*.8:
    chosen=scale;break
  if chosen==1.:
   feasible=[s for s in (.95,.9,.85,.8,.75,.70,.65,.60,.55,.50)if res[str(s)]['supportedDarkFrac']>=old['supportedDarkFrac']*.8]
   if feasible:
    s=min(feasible,key=lambda s:res[str(s)]['multiConflictFrac'])
    if res[str(s)]['multiConflictFrac']<old['multiConflictFrac']*.75:chosen=s
 name=key.replace('_',' ');private[name]={'anchorZ':anchor,'scale':chosen};public[name]={'sampledVertices':len(P),'chosenScale':chosen,'prior':old,'candidate':res[str(chosen)],'allTrials':res};print(name,chosen,old['multiConflictFrac'],res[str(chosen)]['multiConflictFrac'],old['supportedDarkFrac'],res[str(chosen)]['supportedDarkFrac'],flush=True)
(R/'northern-canopy-height-fit-private.json').write_text(json.dumps(private,indent=2));(R/'northern-canopy-height-fit-public.json').write_text(json.dumps({'limits':'Training-only estimated leaf silhouette conflicts, not independent render evidence or tree survey. Crown compression above sampled 5th percentile, grounded trunks preserved.','trees':public},indent=2))
