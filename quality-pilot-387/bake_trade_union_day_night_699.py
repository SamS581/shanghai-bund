"""Rectify previously licensed, packed Trade Union front references to the
measured window plane. Separate actual daytime/nighttime appearance; each
uses reserved landmark checks, not a wholly independent photo validation."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
p=Path('quality-pilot-387/trade-union-front-689');r=json.load(open(p/'window-axes-690-private.json'));m=json.load(open(p/'front-clean-696-private.json'));n0,n1=m['alongRangeM'];y0,y1=-3.4,30.;W,H=960,1340;N=np.array(r['windowAxesAlongM']);Y=[r['upperWindowCenterY'],r['lowerWindowCenterY']]
world=np.array([[n,y] for y in Y for n in N],dtype='f4')
srcs={
'day':(p/'existing-day-reference-698.webp',np.array([[111,562],[196,562],[383,558],[497,558],[681,562],[766,562],[109,695],[194,695],[379,694],[492,694],[676,695],[758,695]],'f4')),
'night':(Path('bund-progress/public/facades/communications-panorama-night.webp'),np.array([[232,373],[286,372],[401,374],[470,373],[582,373],[632,374],[232,465],[286,465],[401,466],[470,466],[582,466],[632,467]],'f4')/2)
}
xx,yy=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5);P=np.stack([xx,yy],-1).astype('f4')
report={}
for mode,(file,uv) in srcs.items():
 # Two separated windows withheld on each row before fit.
 te=np.array([1,4,8,11]);tr=np.array([i for i in range(12) if i not in te])
 fit,_=cv2.findHomography(world[tr],uv[tr],method=0);pred=cv2.perspectiveTransform(world[None],fit)[0];err=np.linalg.norm(pred-uv,axis=1)
 # Refine all landmarks after reserved diagnostic, not using route holdout.
 fit,_=cv2.findHomography(world,uv,method=0)
 tex=np.asarray(Image.open(file).convert('RGBA'),dtype='f4')/255
 pos=cv2.perspectiveTransform(P,fit);rgba=cv2.remap(tex,pos[...,0],pos[...,1],cv2.INTER_CUBIC);rgba=np.clip(rgba,0,1)
 valid=(rgba[...,3]>.35)&(pos[...,0]>=1)&(pos[...,0]<tex.shape[1]-2)&(pos[...,1]>=1)&(pos[...,1]<tex.shape[0]-2)
 if mode=='day':valid&=~((yy>18)&(rgba[...,2]>rgba[...,0]+.055)&(rgba[...,2]>rgba[...,1]+.025))
 else:valid&=~((yy>19)&(rgba[...,0]<.16)&(rgba[...,1]<.12)) # night sky outside solid silhouette
 alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4,0,1)*rgba[...,3]
 rgba[...,3]=alpha;Image.fromarray((rgba*255).astype('u1'),'RGBA').save(p/f'{mode}-front-699-rgba.png')
 report[mode]={'source':str(file),'sourceSize':list(tex.shape[:2][::-1]),'reservedMedianPx':float(np.median(err[te])),'trainingMedianPx':float(np.median(err[tr])),'maxReservedPx':float(np.max(err[te])),'atlasCoveredTexels':int(valid.sum()),'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'homography':fit.tolist(),'limits':'Previously licensed reference, rectified using measured window positions. Same reference landmark check only; not independent whole photograph. Upper-depth variation approximate.'}
(p/'day-night-699-private.json').write_text(json.dumps(report,indent=2));print(report)
