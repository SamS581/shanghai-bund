"""Fit spatial lamp attenuation to actual night promenade photographs. Local
calibration only; no claim that dark clothing or moving shadows are geometry.
Ground rays constrained to observed paving, below horizon, low chroma. Fit
on predeclared training images; compare fixed support in independent photos."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear
from PIL import Image
from build_route_native_pavement import plane
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('routeDir',type=Path);p.add_argument('night',type=Path);p.add_argument('rigid',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 m=json.load(open(a.scene/'scene-manifest.json'));g=m['pavement'];path=np.array(m['splat']['routePointsM']);path=path[path[:,2].argsort()];j=json.load(open(a.night/'manifest.json'));align=json.load(open(a.rigid))['results']['night'];A=np.array(align['worldFromRelativeModel']);pivot=np.array(align['pivotWorldM'])
 lamps=[]
 for fn in ['mapillary-route-lamps.json','mapillary-far-south-lamps.json','mapillary-next-south-lamps.json','mapillary-next-north-lamps.json','mapillary-490-south-lamps.json']:
  for v in json.load(open(a.routeDir/fn))['fixtures']:
   x,y,z=v['centerWorldM']
   if 'next-south' in fn and z<=112:continue
   lamps.append((x,z,v['heightAboveFittedGroundM']))
 L=np.array(lamps);assert len(L)==44
 tiles=[(t,np.asarray(Image.open(a.scene/t['file']).convert('RGBA'))) for t in g['tiles']]
 W,H=768,576;fx=625.6730469091/2;fy=fx;xx,yy=np.meshgrid((np.arange(W)+.5-W/2)/fx,(np.arange(H)+.5-H/2)/fy);ray=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
 records=[]
 for v in j['views']:
  C=pivot+A@(np.array(v['cameraWorldM'])-pivot);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix()@A.T
  d=ray@R;safe=np.where(abs(d[...,1])>1e-6,d[...,1],-1e-6);lam=(plane(C[0],C[2],g)-C[1])/safe
  for _ in range(5):
   X=C[0]+lam*d[...,0];Z=C[2]+lam*d[...,2];lam=(plane(X,Z,g)-C[1])/safe
  X=C[0]+lam*d[...,0];Z=C[2]+lam*d[...,2];physical=(lam>0)&(lam<10)&(d[...,1]<-.20)&(np.arange(H)[:,None]>H*.71)&(abs(X-np.interp(Z,path[:,2],path[:,0]))<5)
  col=np.zeros((H,W,4),np.uint8)
  for t,im in tiles:
   x0,z0,x1,z1=t['boundsXZ'];region=physical&(X>=x0)&(X<x1)&(Z>=z0)&(Z<z1)
   if not region.any():continue
   u=((X-x0)/t['texelM']-.5).astype(np.float32);w=((Z-z0)/t['texelM']-.5).astype(np.float32);col[region]=cv2.remap(im,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[region]
  name=v['name'];folder=a.night/v['role'];rgb=np.asarray(Image.open(folder/'images'/name).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255
  maskfiles=[folder/'masks'/(name+'.png'),folder/'masks'/(Path(name).stem+'.png')];mp=next((q for q in maskfiles if q.exists()),None)
  if mp is None:continue
  mask=np.asarray(Image.open(mp).convert('L').resize((W,H),Image.Resampling.NEAREST))>245
  lum=rgb.mean(2);eligible=physical&(col[...,3]>250)&mask&(rgb.max(2)-rgb.min(2)<.16)&(lum>.06)&(lum<.52)&(col[...,:3].mean(2)>45)
  # Sample sparse pixels to bound memory; reject high-contrast moving-object edges.
  gray=rgb.mean(2);grad=np.sqrt(cv2.Sobel(gray,cv2.CV_32F,1,0)**2+cv2.Sobel(gray,cv2.CV_32F,0,1)**2);eligible&=grad<.20;ix=np.flatnonzero(eligible.ravel())[::11]
  if len(ix)<100:continue
  x=X.ravel()[ix];z=Z.ravel()[ix];D=(x[:,None]-L[:,0])**2+(z[:,None]-L[:,1])**2
  # normalized near-nadir Lambert flux, bounded 0..1 per lamp.
  flux=np.sum(L[:,2]**3/(D+L[:,2]**2)**1.5,axis=1)
  Xreg=np.column_stack([np.ones(len(ix)),flux]);src=col.reshape(-1,4)[ix,:3]/255.;target=rgb.reshape(-1,3)[ix]
  records.append((v,Xreg,src,target));print(v['role'],v['photoId'],len(ix),float(np.median(flux)),flush=True)
 train=[r for r in records if r[0]['role']=='train'];held=[r for r in records if r[0]['role']=='holdout'];assert train and held
 X=np.concatenate([r[1] for r in train]);src=np.concatenate([r[2] for r in train]);target=np.concatenate([r[3] for r in train]);beta=[];base=[]
 for c in range(3):
  y=target[:,c];M=X*src[:,c,None];b=np.array([.35,.3])
  for _ in range(6):
   err=y-M@b;s=max(np.median(abs(err))/.6745,.025);weight=np.minimum(1,1.5*s/np.maximum(abs(err),1e-6));b=lsq_linear(M*weight[:,None]**.5,y*weight**.5,bounds=([.04,0],[1.2,2.])).x
  beta.append(b.tolist());base.append(float(np.median(y/np.maximum(src[:,c],.01))))
 results=[]
 for v,M,src,tgt in records:
  if v['role']!='holdout':continue
  pred=src*(M@np.array(beta).T);old=src*np.array(base);results.append({'photoId':v['photoId'],'pixels':len(src),'flatMAE':float(np.mean(abs(old-tgt))),'lampMAE':float(np.mean(abs(pred-tgt)))})
 n=[r['pixels'] for r in results];rep={'ambientRGB':[b[0] for b in beta],'lampRGB':[b[1] for b in beta],'flatRGB':base,'trainPhotos':len(train),'trainSamples':len(X),'holdout':results,'flatMAE':float(np.average([r['flatMAE'] for r in results],weights=n)),'lampMAE':float(np.average([r['lampMAE'] for r in results],weights=n)),'limits':'Inferred local illumination, actual night RGB sample selection not semantic ground truth. Strong occlusion and approximate absolute alignment, no exposure normalization. Extrapolating across route is approximate.'}
 (a.out/'report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if __name__=='__main__':main()
