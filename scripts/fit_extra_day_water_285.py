"""Owner-authorized sunny water training-only directional color and
world-scale residual texture. No skyline, persons, rail, or raw images exported.
"""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)
root=Path('owner-extra-day-277-private');out=Path('day-water-285-private');out.mkdir(exist_ok=True);m=json.load(open(root/'manifest.json'));S=512;size=9.
# Conservative water-only polygons inspected on the training photographs.
polys={2:[[.11,.68],[.89,.68],[.89,.96],[.11,.96]],3:[[.35,.70],[.94,.70],[.94,.91],[.50,.84]],4:[[.08,.65],[.92,.65],[.92,.92],[.08,.92]],6:[[.08,.70],[.92,.70],[.92,.93],[.08,.93]],7:[[.08,.73],[.92,.73],[.92,.94],[.08,.94]]}
samples=[];residuals=[];cols=[];features=[];counts=[]
for q in m['views']:
 i=int(Path(q['name']).stem[-2:])
 if i not in polys:continue
 C=np.array(q['cameraWorldM']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.array(q['K']);w,h=q['size'];im=np.array(Image.open(root/'train/images'/q['name']).convert('RGB'),np.float32)/255
 mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(polys[i])*[w,h]).astype(np.int32)],1)
 yy,xx=np.where(mask[::8,::8]);xx=xx*8;yy=yy*8;ray=np.column_stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones(len(xx))])@R;ray/=np.linalg.norm(ray,axis=1,keepdims=True);n=-ray[:,1];d=(C[1]+5.6)/np.maximum(n,1e-6);ok=(n>.025)&(n<.6)&(d<180)&(d>8)&(ray[:,0]>.45)
 if ok.any():
  c=im[yy,xx][ok];r=ray[ok];n=n[ok];z=np.clip((C[2]-40)/260,-1,1);t=r[:,2]
  x=np.column_stack([np.ones(len(t)),n,n*n,t,t*t,n*t,np.full(len(t),z),n*z]);features.append(x);cols.append(c);counts.append(int(len(x)))
 xy=np.meshgrid((np.arange(48)+.5)/48*size-size/2,(np.arange(48)+.5)/48*size-size/2);best=None
 for dx in np.arange(12,70,4):
  for dz in np.arange(-32,33,4):
   X=C[0]+dx+xy[0];Z=C[2]+dz+xy[1];P=np.stack([X,np.full_like(X,-5.6),Z],-1);pc=(P-C)@R.T;u=(K[0,0]*pc[...,0]/pc[...,2]+K[0,2]).astype(np.float32);v=(K[1,1]*pc[...,1]/pc[...,2]+K[1,2]).astype(np.float32);k=cv2.remap(mask,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
   if k.mean()<.999 or np.any(pc[...,2]<=0):continue
   patch=cv2.remap(im,u,v,cv2.INTER_LINEAR);gray=patch.mean(-1);res=gray-cv2.GaussianBlur(gray,(0,0),3.5);score=np.std(res)-.00012*dx
   if best is None or score>best[0]:best=(score,dx,dz)
 if best is None:continue
 _,dx,dz=best;X,Z=np.meshgrid(C[0]+dx+(np.arange(S)+.5)/S*size-size/2,C[2]+dz+(np.arange(S)+.5)/S*size-size/2);P=np.stack([X,np.full_like(X,-5.6),Z],-1);pc=(P-C)@R.T;u=(K[0,0]*pc[...,0]/pc[...,2]+K[0,2]).astype(np.float32);v=(K[1,1]*pc[...,1]/pc[...,2]+K[1,2]).astype(np.float32);patch=cv2.remap(im,u,v,cv2.INTER_LINEAR);res=patch-cv2.GaussianBlur(patch,(0,0),20);res-=res.mean((0,1));res=np.clip(res,-.13,.13);samples.append(res);residuals.append({'std':res.std((0,1)).tolist(),'pixels':S*S})
assert len(samples)>=2 and len(cols)>=3
# Robust ridge centered at existing flat fit; holdout unexamined.
X=np.concatenate(features);Y=np.concatenate(cols);old=np.zeros((8,3));old[0]=[.35986,.39018,.38912];old[1]=[-.05718,-.09705,-.22801]
# Keep extrapolation controlled; robust low-frequency fit.
reg=np.diag([.001,.015,.25,.06,.16,.20,.12,.24])*len(X)
wt=np.ones(len(X));coef=old.copy()
for i in range(5):
 coef=np.linalg.solve(X.T@(wt[:,None]*X)+reg,X.T@(wt[:,None]*Y)+reg@old)
 e=np.abs(X@coef-Y).mean(1);wt=np.minimum(1,.045/(e+1e-6))
# Use two strongest independent crops as spatially separate patches, not
# averaging unrelated wave positions (which erases detail).
rank=sorted(samples,key=lambda t:float(t.std()),reverse=True);res=rank[0].copy()
# Seam fade in a 32-pixel band. Real high-frequency color remains elsewhere.
a=np.minimum(np.arange(S),np.arange(S)[::-1]);fade=np.minimum(1,a/30.);res*=np.outer(fade,fade).astype(np.float32)[...,None]
enc=np.uint8(np.clip(.5+res*3,0,1)*255+.5);Image.fromarray(enc).save(out/'sunny-water-ripple.png');rep={'textureFile':'sunny-water-ripple.png','scaleM':size,'strength':.35,'coefficients':coef.tolist(),'trainingPhotos':len(counts),'trainingRays':int(sum(counts)),'waterCrops':len(samples),'trainingOldMAE':float(np.abs(X@old-Y).mean()),'trainingFitMAE':float(np.abs(X@coef-Y).mean()),'source':'Owner-authorized private training-only residual and directional water color; no original photographs included','limits':'Low-frequency regularized apparent water color and one rectified residual patch, not measured wave motion; sunny lighting only; unknown geometry inferred.'}
json.dump(rep,open(out/'report.json','w'),indent=2);print(rep)
