"""Training-only anonymous torso-class coverage projected on provisional
endpoint exterior grid. Relative activity, not counts or identities."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path(__file__).resolve().parent;d=p/'endpoint-native-1044';out=p/'endpoint-surface-1052';V=[q for q in json.load(open(d/'views-1044-private.json')) if q['role']=='train'];plans=json.load(open(out/'plan-1052-private.json'))['plans'];report=[]
for direction,sign in [('north',-1),('south',1)]:
 S=np.asarray(plans[direction]['stationsM']);z0=S[0,0];sd=abs(S[:,0]-z0);D=min(sd[-1],110);D0=np.arange(.75,D,.75);F=np.linspace(.06,.94,13);z=z0+sign*D0;left=np.interp(D0,sd,S[:,1]);right=np.interp(D0,sd,S[:,2]);y=np.interp(D0,sd,S[:,3]);X=left[:,None]+(right-left)[:,None]*F;Y=np.broadcast_to(y[:,None,None]+np.array([.65,1.10,1.48]),(len(z),len(F),3));Z=np.broadcast_to(z[:,None,None],Y.shape);P=np.stack([np.broadcast_to(X[:,:,None],Y.shape),Y,Z],-1)
 H=np.zeros(P.shape[:-1],dtype=int);E=np.zeros_like(H);C=np.zeros(P.shape[:2],dtype=int)
 for q in [q for q in V if q['heading']==direction]:
  a=(P-np.asarray(q['C']))@np.asarray(q['R']).T;depth=a[...,2];uv=a[...,:2]/np.maximum(depth[...,None],.01)*q['F']+[700,425]
  L=np.asarray(Image.open(d/(q['name']+'-labels-private.png')));U=np.rint(uv[...,0]).astype(int);T=np.rint(uv[...,1]).astype(int);ok=(depth>5)&(depth<100)&(U>=0)&(U<1400)&(T>=390)&(T<850)
  lab=L[np.clip(T,0,849),np.clip(U,0,1399)];H+=ok&np.isin(lab,[11,12]);E+=ok;C+=ok.any(-1)
 S0=H.sum(-1)/np.maximum(1,E.sum(-1));S1=gaussian_filter(S0,(2,.7),mode='nearest');S1[C<2]=0
 np.savez_compressed(out/(direction+'-crowd-1060-private.npz'),distanceM=D0,lateralFraction=F,smoothedOccupancy=S1,eligibleViews=C)
 bands=[]
 for low in np.arange(0,D,10):
  k=(D0>=low)&(D0<low+10);m=S1[k];c=C[k]
  bands.append({'distanceM':float(low),'meanRelativeCoverage':float(m.mean()),'westThird':float(m[:,:4].mean()),'centerThird':float(m[:,4:9].mean()),'railThird':float(m[:,9:].mean()),'medianEligibleViews':float(np.median(c))})
 report.append({'direction':direction,'eligibleGridPoints':int((C>=2).sum()),'meanCoverage':float(S1[C>=2].mean()),'bands':bands})
 q=np.uint8(np.clip(S1.T,0,1)*255);im=np.stack([q,np.uint8(q*.65),255-q],-1);Image.fromarray(im).resize((900,190),Image.Resampling.NEAREST).save(out/(direction+'-crowd-1060-private.jpg'),quality=95)
(out/'endpoint-crowd-1060-public.json').write_text(json.dumps({'directions':report,'limits':'Projected anonymous torso class occupancy, training only. Ground grade and width approximate; occlusion and merged silhouettes preclude measured population, tracking, identity. Guide synthetic optional context crowd only.'},indent=2));print(report,flush=True)
