"""Fit a low-frequency physically mirrored river response to actual nighttime
water observations from owner's boat. Train on seven original training
photographs and score two withheld photos. No captured moving water pixels
are embedded into the runtime; only fitted reflectance/roughness parameters.
"""
import argparse,json,math
from pathlib import Path
import numpy as np,cv2,torch
from scipy.spatial.transform import Rotation
from PIL import Image
import train_photoreal_adaptive as base
from scipy.optimize import lsq_linear
POLY={'0':[(.04,.75),(.96,.72),(.98,.97),(.02,.97)],'1':[(.05,.76),(.96,.73),(.98,.97),(.02,.97)],'2':[(.04,.76),(.43,.76),(.43,.805),(.04,.805)],'3':[(.055,.725),(.36,.72),(.36,.745),(.055,.75)],'4':[(.06,.725),(.27,.72),(.27,.745),(.06,.755)]}
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('skyline',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=640);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);S=a.side;cv2.setNumThreads(1);torch.set_num_threads(4)
 m=json.load(open(a.dataset/'manifest.json'));O=np.array(json.load(open('farClean/manifest.json'))['worldOriginM']);field,_=base.load(a.skyline,'cpu');bg=np.array([.42,.44,.47],np.float32);flip=np.diag([1.,-1.,1.]);records=[]
 for v in m['views']:
  role=v['role'];name=v['name'];w,h=v['size'];K0=np.array(v['K']);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.array(v['cameraWorldM']);K=np.array([[K0[0,0]*S/w,0,(K0[0,2]+.5)*S/w-.5],[0,K0[1,1]*S/h,(K0[1,2]+.5)*S/h-.5],[0,0,1]],np.float32)
  # A mirrored eye with reflected camera basis and v-axis gives exact
  # planar reflection rays; no source photo projection in this render.
  mirrorC=C.copy();mirrorC[1]=-11.2-C[1];mirrorR=flip@R@flip;VK=K.copy();VK[1,2]=S-1-K[1,2];V=np.eye(4,dtype=np.float32);V[:3,:3]=mirrorR;V[:3,3]=-mirrorR@(mirrorC-O)
  with torch.no_grad():im,t,_=base.render(field,(name,V,VK,None,None,{}),S,'cpu','cpu',2)
  radiance=np.clip(im.numpy()-t.numpy()[...,None]*bg,0,1)[::-1];alpha=(1-t.numpy())[::-1]
  actual=np.asarray(Image.open(a.dataset/role/'images'/name).convert('RGB').resize((S,S),Image.Resampling.LANCZOS),np.float32)/255.
  yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij');ray=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R;ray=ray/np.linalg.norm(ray,axis=-1,keepdims=True);dy=-ray[...,1]
  # Waterline in original 800-long-edge crop. Margin avoids shoreline and
  # moored vessels, plus actual moving foreground reflections remain unsmoothed
  # in source but training target is deliberately low-frequency.
  poly=np.zeros((S,S),np.uint8);cv2.fillPoly(poly,[np.rint(np.asarray(POLY[v['photoId']])*S).astype(np.int32)],255);valid=(poly>0)&(dy>.005)&(ray[...,0]>.15)
  ref=cv2.GaussianBlur(actual,(0,0),2.0,5.0);F=.02+.98*(1-np.clip(dy,0,1))**5
  records.append({'v':v,'target':ref,'raw':actual,'radiance':radiance,'alpha':alpha,'F':F,'valid':valid,'incidence':dy});print(name,role,int(valid.sum()),flush=True)
 train=[r for r in records if r['v']['role']=='train'];held=[r for r in records if r['v']['role']=='holdout'];assert len(train)==4 and len(held)==1
 def feat(r,sx,sy):return cv2.GaussianBlur(r['radiance'],(0,0),sx,sy)
 def fit(sx,sy,mirror):
  xx=[];yy=[]
  for r in train:
   k=r['valid'];f=feat(r,sx,sy);inc=r['incidence'];z=np.stack([np.ones_like(inc),np.clip(inc,0,1)],-1)
   if mirror:z=np.concatenate([z,(f*r['F'][...,None])],-1)
   ids=np.flatnonzero(k)[::8];xx.append(z.reshape(-1,z.shape[-1])[ids]);yy.append(r['target'].reshape(-1,3)[ids])
  A=np.concatenate(xx);B=np.concatenate(yy);weights=np.ones(len(A));coef=None
  for _ in range(5):
   M=A*weights[:,None]**.5;T=B*weights[:,None]**.5;coef=np.zeros((A.shape[1],3));
   for c in range(3):
    lo=np.full(A.shape[1],-2.);hi=np.full(A.shape[1],2.);lo[0]=0;hi[0]=1
    if mirror:lo[2:]=-.35;hi[2:]=.35;lo[2+c]=0;hi[2+c]=2.
    coef[:,c]=lsq_linear(M,T[:,c],bounds=(lo,hi),lsmr_tol='auto').x
   e=np.mean(abs(np.clip(A@coef,0,1)-B),axis=1);weights=np.minimum(1,.09/np.maximum(e,1e-5))
  pred=np.clip(A@coef,0,1);return float(np.mean(abs(pred-B))),coef
 best=None
 for sx in [1.2,2.5,4.5,7.0]:
  for sy in [7.,14.,25.,42.]:
   score,coef=fit(sx,sy,True)
   # Keep color transfer physically monotone for same-channel radiance.
   if np.any(np.diag(coef[2:])<-.000001):continue
   if best is None or score<best[0]:best=(score,sx,sy,coef)
 baseScore,baseCoef=fit(1,1,False);assert best is not None
 _,sx,sy,coef=best;res=[]
 for r in held:
  z=np.stack([np.ones_like(r['incidence']),np.clip(r['incidence'],0,1)],-1);flat=np.clip(z@baseCoef,0,1);f=feat(r,sx,sy);pred=np.clip(np.concatenate([z,(f*r['F'][...,None])],-1)@coef,0,1);k=r['valid'];q={'id':r['v']['photoId'],'waterPixels':int(k.sum()),'baselineMAE':float(np.mean(abs(flat-r['target'])[k])),'mirrorMAE':float(np.mean(abs(pred-r['target'])[k]))};res.append(q);print(q,flush=True)
  for tag,im in [('target',r['target']),('flat',flat),('mirror',pred),('observed',r['raw'])]:
   out0=np.zeros_like(im);out0[k]=im[k];w,h=r['v']['size'];Image.fromarray(np.uint8(np.clip(out0,0,1)*255+.5)).resize((S,round(S*h/w)),Image.Resampling.LANCZOS).save(a.out/(r['v']['photoId']+'-'+tag+'.jpg'),quality=94)
 agg={k:float(np.average([r[k] for r in res],weights=[r['waterPixels'] for r in res])) for k in ['baselineMAE','mirrorMAE']}
 report={'trainingPhotos':len(train),'heldoutPhotos':len(held),'baselineTrainMAE':baseScore,'fittedTrainMAE':best[0],'sigmaPixelX':sx,'sigmaPixelY':sy,'side':S,'ambientRGB':coef[0].tolist(),'incidenceRGB':coef[1].tolist(),'reflectionColorMatrix':coef[2:].tolist(),'flatAmbientRGB':baseCoef[0].tolist(),'flatIncidenceRGB':baseCoef[1].tolist(),'views':res,'aggregate':agg,'limits':'Fitted from blurry low-frequency actual moving-water colors and physically mirrored learned skyline. Approximate water height, dynamic ripples not captured or reproduced, test on a single held-out photo from the same owner daylight walk.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
