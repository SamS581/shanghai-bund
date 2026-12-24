"""Cross-time FAR-only rotation diagnostic against known dusk geometry.
Uses solely TRAINING images and a frozen training-only Gaussian depth proxy.
Camera-level held-out training checks test one shared rotation correction.
Original day/night whole-photo holdouts are never used by this script.
"""
import argparse,importlib.util,json,zipfile,functools
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def fit(A,B):
 U,_,V=np.linalg.svd(A.T@B);M=V.T@U.T
 if np.linalg.det(M)<0:V[-1]*=-1;M=V.T@U.T
 return M
def angle(A,B):return np.degrees(np.arccos(np.clip(np.sum(unit(A)*unit(B),axis=-1),-1,1)))
def robust(A,B,rng,threshold=.7):
 if len(A)<5:return np.eye(3),np.zeros(len(A),bool)
 best=np.zeros(len(A),bool)
 for _ in range(400):
  i=rng.choice(len(A),3,replace=False);r=fit(A[i],B[i]);k=angle(A@r.T,B)<threshold
  if k.sum()>best.sum():best=k
 if best.sum()<5:return np.eye(3),best
 r=fit(A[best],B[best]);return r,angle(A@r.T,B)<threshold
def main():
 p=argparse.ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('far',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=640);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);S=a.side;cv2.setNumThreads(1)
 fm=json.load(open(a.farManifest));O=np.array(fm['worldOriginM']);field=np.load(a.far);D={k:field[k] for k in ['means','scales','quats','opacities','sh']}
 with zipfile.ZipFile(a.capture) as z:poses=[q for q in json.load(z.open('poses.json'))['poses'] if q['role']=='train']
 centers=np.array([q['cameraLocalM'] for q in poses]);rng=np.random.default_rng(20261224);sift=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.008);bf=cv2.BFMatcher();clahe=cv2.createCLAHE(clipLimit=3,tileGridSize=(8,8))
 def gray(rgb):return clahe.apply(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
 @functools.lru_cache(maxsize=3)
 def pano(i):
  with Image.open(a.originals/(poses[i]['id']+'.jpg')) as im:return np.asarray(im.convert('RGB'))
 allreport={}
 for mode in ['day','night']:
  rows,_=base.data(a.lighting/mode,'train',S);gather=[];per=[]
  for row in rows:
   name,V0,K,impath,maskpath,v=row;R=V0[:3,:3];C=np.asarray(v['cameraWorldM']);rgb=np.asarray(Image.open(impath).convert('RGB').resize((S,S),Image.Resampling.LANCZOS));mask=np.asarray(Image.open(maskpath).convert('L').resize((S,S),Image.Resampling.NEAREST));key,desc=sift.detectAndCompute(gray(rgb),mask)
   if desc is None or len(desc)<2:continue
   yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij');rays=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);world=rays@R
   matches={}
   for i in np.argsort(np.linalg.norm(centers-C,axis=1))[:2]:
    q=poses[i];Q=np.asarray(q['rotationCameraToWorld'],np.float32);ray=world@Q;norm=np.linalg.norm(ray,axis=-1);source=pano(int(i));u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*source.shape[1]/(2*np.pi)-.5;w=(.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*source.shape[0]-.5;ref=cv2.remap(source,u.astype(np.float32),w.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    V=V0.copy();V[:3,3]=-R@(centers[i]-O);d,sigma,alpha=mod.raster_depth(D,(name,V,K,None,None,None),S);valid=(d>180)&(alpha>.7)&(sigma<np.maximum(25,d*.07));rk,rd=sift.detectAndCompute(gray(ref),np.uint8(valid)*255)
    if rd is None or len(rd)<2:continue
    ab={u.queryIdx:u.trainIdx for k in bf.knnMatch(rd,desc,k=2) if len(k)==2 for u,v2 in [k] if u.distance<.78*v2.distance};ba={u.queryIdx:u.trainIdx for k in bf.knnMatch(desc,rd,k=2) if len(k)==2 for u,v2 in [k] if u.distance<.78*v2.distance}
    for j,k in ab.items():
     if ba.get(k)!=j:continue
     xy=np.array(rk[j].pt);uv=np.array(key[k].pt)
     if np.linalg.norm(xy-uv)>75:continue
     x,y=np.rint(xy).astype(int);x=np.clip(x,0,S-1);y=np.clip(y,0,S-1)
     if not valid[y,x]:continue
     P=centers[i]+world[y,x]*d[y,x];target=np.array([(uv[0]-K[0,2])/K[0,0],(uv[1]-K[1,2])/K[1,1],1.])@R
     matches.setdefault(k,[]).append((P,target))
   AA=[];BB=[]
   for k,vv in matches.items():
    P=np.median([q[0] for q in vv],axis=0)
    if len(vv)>1 and max(np.linalg.norm(q[0]-P) for q in vv)>30:continue
    AA.append(unit(P-C));BB.append(unit(vv[0][1]))
   A=np.array(AA);B=np.array(BB)
   if len(A)<5:per.append({'photoId':v['photoId'],'matches':len(A),'inliers':0});continue
   M,ok=robust(A,B,rng);sh=float(np.degrees(Rotation.from_matrix(M).magnitude()));after=angle(A@M.T,B);prior=angle(A,B)
   rep={'photoId':v['photoId'],'matches':len(A),'inliers':int(ok.sum()),'priorMedianDeg':float(np.median(prior)),'afterMedianDeg':float(np.median(after)),'rotationDeg':sh}
   per.append(rep);print(mode,rep,flush=True)
   if ok.sum()>=6 and sh<7:gather.append((v['photoId'],A[ok],B[ok]))
  if len(gather)>=4:
   gtrain=[g for j,g in enumerate(gather) if j%4!=0];geval=[g for j,g in enumerate(gather) if j%4==0];A=np.concatenate([g[1] for g in gtrain]);B=np.concatenate([g[2] for g in gtrain]);M,k=robust(A,B,rng,threshold=.8);E=np.concatenate([g[1] for g in geval]);F=np.concatenate([g[2] for g in geval]);prior=float(np.median(angle(E,F)));post=float(np.median(angle(E@M.T,F)));sh=float(np.degrees(Rotation.from_matrix(M).magnitude()));eligible=post<prior*.75 and post<.8 and sh<5
   stats={'fitPhotos':len(gtrain),'validationTrainingPhotos':len(geval),'fitMatches':len(A),'fitInliers':int(k.sum()),'validationMatches':len(E),'priorMedianDeg':prior,'afterMedianDeg':post,'rotationDeg':sh,'accepted':eligible,'worldCorrection':M.tolist()}
  else:stats={'accepted':False,'reason':'insufficient independently aligned training photos','alignedTrainingPhotos':len(gather)}
  allreport[mode]={'perPhoto':per,'global':stats};print(mode,stats,flush=True)
 (a.out/'report.json').write_text(json.dumps({'results':allreport,'limits':'Cross-time training-only learned-depth and photograph feature diagnostic. Whole-photo holdouts not accessed. Global correction accepted only when distinct training cameras improve.'},indent=2))
if __name__=='__main__':main()
