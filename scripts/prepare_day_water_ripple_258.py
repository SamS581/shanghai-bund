"""Extract only high-frequency water residual textures from owner-authorized
training photos (no people, skyline or source metadata). Approximate planar
rectification used solely to set scale. Private source crops are not published."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)
root=Path('owner-day-native-private-248');out=Path('day-water-ripple-258');out.mkdir(exist_ok=True);m=json.load(open(root/'manifest.json'));S=512;size=10.
samples=[];details=[]
for q in m['views']:
 if q['role']!='train' or q['photoId'] not in ['0','1']:continue
 C=np.array(q['cameraWorldM']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.array(q['K']);w,h=q['size'];im=np.array(Image.open(root/'train/images'/q['name']).convert('RGB'),np.float32)/255
 # Known training-water polygon, conservative margin (no boats, no horizon).
 poly=np.zeros((h,w),np.uint8);cv2.fillPoly(poly,[np.rint(np.array([[.12,.79],[.88,.76],[.88,.96],[.12,.96]])*[w,h]).astype(np.int32)],1)
 # Search square candidates in the visible near water, using only geometric
 # coverage and texture variance, not any holdout. Prefer 20-65m distance.
 xy=np.meshgrid((np.arange(60)+.5)/60*size-size/2,(np.arange(60)+.5)/60*size-size/2);best=None
 for dx in np.arange(22,68,4):
  for dz in np.arange(-28,29,4):
   xx=C[0]+dx+xy[0];zz=C[2]+dz+xy[1];P=np.stack([xx,np.full_like(xx,-5.6),zz],-1);pc=(P-C)@R.T;u=(K[0,0]*pc[...,0]/pc[...,2]+K[0,2]).astype(np.float32);v=(K[1,1]*pc[...,1]/pc[...,2]+K[1,2]).astype(np.float32);k=cv2.remap(poly,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
   if k.mean()<.995 or np.any(pc[...,2]<=0):continue
   patch=cv2.remap(im,u,v,cv2.INTER_LINEAR);gray=patch.mean(-1);res=gray-cv2.GaussianBlur(gray,(0,0),4);score=np.std(res)-.0002*dx
   if best is None or score>best[0]:best=(score,dx,dz)
 if best is None:continue
 _,dx,dz=best;xx,zz=np.meshgrid(C[0]+dx+(np.arange(S)+.5)/S*size-size/2,C[2]+dz+(np.arange(S)+.5)/S*size-size/2);P=np.stack([xx,np.full_like(xx,-5.6),zz],-1);pc=(P-C)@R.T;u=(K[0,0]*pc[...,0]/pc[...,2]+K[0,2]).astype(np.float32);v=(K[1,1]*pc[...,1]/pc[...,2]+K[1,2]).astype(np.float32);patch=cv2.remap(im,u,v,cv2.INTER_LINEAR);res=patch-cv2.GaussianBlur(patch,(0,0),28);res-=res.mean((0,1));res=np.clip(res,-.125,.125);samples.append(res)
 details.append({'textureStdRGB':res.std((0,1)).tolist(),'samples':S*S})
assert samples
# Fade opposite edges to a common residual, avoiding a hard UV seam.
res=np.mean(samples,axis=0);a=np.minimum(np.arange(S),np.arange(S)[::-1]);fade=np.minimum(1,a/30.);fade=np.outer(fade,fade).astype(np.float32);res*=fade[...,None]
enc=np.uint8(np.clip(.5+res*4,0,1)*255+.5);Image.fromarray(enc).save(out/'day-water-ripple.png');rep={'textureFile':'day-water-ripple.png','scaleM':size,'strength':.25,'textureStdRGB':res.std((0,1)).tolist(),'trainingWaterCrops':len(samples),'source':'Owner-authorized training-only river water, high-frequency residual; raster and original photographs are private deliverables only','details':details,'limits':'Physically rectified approximate water plane, residual texture only, not actual animated wave field. Global brightness and reflected city lighting are separate.'};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep)
