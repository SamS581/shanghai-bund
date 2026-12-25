"""Photometric vertical plane sweep anchored by the two previously triangulated
green-glazed corner controls. Uses only registered training images; reserves 220
for independent model selection check, never uses whole-photo holdouts."""
from pathlib import Path
import cv2,json,numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import differential_evolution
cv2.setNumThreads(1)
p=Path('quality-pilot-387/bund-center-neighbor-952');M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest-private.json'))['sources']}
anchor=np.array(json.load(open('quality-pilot-387/bund-center-871/neighbor-fit-886-public.json'))['tracks']['frontCornerUpperGlass']['worldM'])
# Fixed source polygons. The base and occlusions are excluded from the geometry fitting.
polys={160:[(488,356),(573,354),(568,526),(491,517)],175:[(487,357),(573,355),(570,525),(490,520)],183:[(488,357),(573,355),(570,518),(489,526)],199:[(484,356),(573,354),(571,527),(484,515)],220:[(481,355),(573,352),(570,482),(531,463),(485,422)],235:[(481,356),(574,351),(570,424),(480,430)],245:[(479,355),(574,351),(569,426),(481,425)],260:[(479,352),(573,351),(568,392),(481,419)],275:[(478,351),(573,350),(570,472),(478,473)],292:[(476,352),(573,350),(570,470),(476,470)]}
D={};ms={}
for k,poly in polys.items():
 im=cv2.imread(str(p/f'view-{k}.jpg'));a=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4')/255
 # Preserve real feature structure while reducing exposure differences.
 loc=gaussian_filter(a,5);hp=a-loc
 D[k]=np.stack((a,hp),-1)
 mask=np.zeros(a.shape,'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],1);ms[k]=cv2.erode(mask,np.ones((5,5),'u1'))
ref=199;reserve=220;train=[160,175,183,235,245,260,275,292]
q=M[ref];C=np.asarray(q['cameraWorldM']);R=np.asarray(q['rotationWorldToCamera']);f=q['focalPx'];s=np.asarray(q['imageSize'])/2
Y,X=np.mgrid[:864:2,:1152:2];u=np.stack((X,Y),-1)[ms[ref][::2,::2]>0].astype('f4');r=np.c_[(u+.5-s)/f,np.ones(len(u))]@R
refpix=D[ref][u[:,1].astype(int),u[:,0].astype(int)]
def samples(angle,offset,keys):
 n=np.array([np.cos(angle),0,np.sin(angle)]);dist=((anchor-C)@n+offset)/(r@n);W=C+dist[:,None]*r
 vals=[]
 for k in keys:
  m=M[k];v=(W-np.array(m['cameraWorldM']))@np.array(m['rotationWorldToCamera']).T;uv=v[:,:2]/v[:,2:]*m['focalPx']+np.array(m['imageSize'])/2-.5
  uv=uv.astype('f4');valid=cv2.remap(ms[k],uv[:,0].reshape(-1,1),uv[:,1].reshape(-1,1),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).ravel()>0
  col=cv2.remap(D[k],uv[:,0].reshape(-1,1),uv[:,1].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).reshape(-1,2)
  # Fixed support threshold and penalties avoid improving merely by dropping overlap.
  if valid.sum()<100:continue
  delta=col[valid]-refpix[valid];delta[:,0]-=np.median(delta[:,0]);score=np.median(np.abs(delta[:,0]))+.8*np.mean(np.minimum(np.abs(delta[:,1]),.12))
  vals.append({'key':k,'pixels':int(valid.sum()),'error':float(score),'coverage':float(valid.mean())})
 return vals
def obj(v):
 scores=samples(*v,train)
 if len(scores)<len(train)-1:return 1.
 return float(np.mean([s['error'] for s in scores])+.015*(1-np.mean([s['coverage'] for s in scores])))
prior=np.array([np.arctan2(-.23,.973),0.]);out=differential_evolution(obj,[(np.deg2rad(-40),np.deg2rad(15)),(-2.5,2.5)],popsize=7,maxiter=18,seed=954,polish=True,tol=.002)
a,b=out.x
fit={'planeAnchorWorldM':anchor.tolist(),'normalXZ':[float(np.cos(a)),float(np.sin(a))],'offsetM':float(b),'priorNormalXZ':[float(np.cos(prior[0])),float(np.sin(prior[0]))],'priorTrainScore':obj(prior),'fitTrainScore':obj(out.x),'train':samples(a,b,train),'reservePrior':samples(*prior,[reserve]),'reserveCandidate':samples(a,b,[reserve]),'reserveTrainingView':reserve,'sourceMaskPolygons':{str(k):v for k,v in polys.items()},'limits':'Radiance-based vertical plane fit anchored to a measured corner, not independently measured full plane. Excludes whole-photo holdouts; geometry only candidate if reserve improves with similar support.'}
(p/'neighbor-plane-954-public.json').write_text(json.dumps(fit,indent=2));print(json.dumps(fit,indent=2))
