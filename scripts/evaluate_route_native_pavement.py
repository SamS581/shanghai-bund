"""Independent holdout comparison of native and older pavement atlases at true
calibrated camera poses. Scoring uses only the same observed static ground rays.
No holdout data alters textures or geometry.
"""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from build_route_native_pavement import plane,project
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('route',type=Path);p.add_argument('old',type=Path);p.add_argument('atlas',type=Path);p.add_argument('out',type=Path);p.add_argument('--size',type=int,default=512);a=p.parse_args();cv2.setNumThreads(2);a.out.mkdir(exist_ok=True,parents=True)
 g=json.load(open(a.route))['ground'];m=json.load(open(a.atlas/'manifest.json'));old=np.asarray(Image.open(a.old).convert('RGBA'));ox,oz,*_=g['boundsXZ'];ot=g['texelM'];tiles=[(t,np.asarray(Image.open(a.atlas/t['file']).convert('RGBA'))) for t in m['tiles']]
 N=a.size;f=N/2/np.tan(np.radians(44));xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);res=[]
 with zipfile.ZipFile(a.capture) as z:
  q=[q for q in json.load(z.open('poses.json'))['poses'] if q['role']=='holdout']
  for v in q:
   id=v['id'];C=np.array(v['cameraLocalM']);Q=np.array(v['rotationCameraToWorld']);
   if not any(t['boundsXZ'][1]-23<=C[2]<=t['boundsXZ'][3]+23 for t,_ in tiles):continue
   lab=np.asarray(Image.open(io.BytesIO(z.read('holdout/'+id+'-labels.png'))))
   with Image.open(a.originals/(id+'.jpg')) as im:im.load();assert im.size==(7680,3840);rgb=np.asarray(im.convert('RGB'))
   dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),np.uint8))
   for heading in [0,90,180,270]:
    h,t=np.radians([heading,-55]);front=np.array([np.cos(t)*np.sin(h),np.sin(t),-np.cos(t)*np.cos(h)]);right=np.array([np.cos(h),0,np.sin(h)]);up=np.cross(right,front)
    rays=front+xx[...,None]*right+yy[...,None]*(-up)
    dy=rays[...,1];safe=np.where(abs(dy)>1e-7,dy,-1e-7)
    lam=(plane(C[0],C[2],g)-C[1])/safe
    for _ in range(6):
     X=C[0]+lam*rays[...,0];Z=C[2]+lam*rays[...,2];lam=(plane(X,Z,g)-C[1])/safe
    X=C[0]+lam*rays[...,0];Z=C[2]+lam*rays[...,2]
    physical=(lam>0)&(lam<23)&(abs(C[1]+lam*dy-plane(X,Z,g))<.02)
    lu,lv=project(rays@Q,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dynamic=cv2.remap(dyn,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
    eligible=np.isin(lbl,[0,1])&(dynamic==0)&physical
    oldPix=cv2.remap(old,((X-ox)/ot-.5).astype(np.float32),((Z-oz)/ot-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    newPix=np.zeros_like(oldPix)
    for spec,im in tiles:
     x0,z0,x1,z1=spec['boundsXZ'];tex=spec['texelM'];region=(X>=x0)&(X<x1)&(Z>=z0)&(Z<z1)&physical
     if not region.any():continue
     s=cv2.remap(im,((X-x0)/tex-.5).astype(np.float32),((Z-z0)/tex-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);newPix[region]=s[region]
    valid=eligible&(oldPix[...,3]>250)&(newPix[...,3]>250)
    if valid.sum()<100:continue
    u,w=project(rays@Q,rgb.shape[1],rgb.shape[0]);ref=cv2.remap(rgb,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    err=lambda pix:float(np.abs(pix[valid,:3].astype(np.float32)-ref[valid].astype(np.float32)).mean()/255)
    rep={'id':id,'heading':heading,'eligible':int(eligible.sum()),'supportedByBoth':int(valid.sum()),'oldMAE':err(oldPix),'newMAE':err(newPix)};res.append(rep);print(rep,flush=True)
    if len(res)<=8 or len(res)%12==0:
     for label,data in [('reference',ref),('old',oldPix),('native',newPix)]:
      out=np.zeros_like(newPix);out[valid,:3]=data[valid,:3];out[valid,3]=255;Image.fromarray(out).save(a.out/f'{id}-{heading}-{label}.png')
 weights=[r['supportedByBoth'] for r in res];assert res
 report={'tilesEvaluated':len(tiles),'views':res,'validPixels':sum(weights),'weightedOldMAE':float(np.average([r['oldMAE'] for r in res],weights=weights)),'weightedNewMAE':float(np.average([r['newMAE'] for r in res],weights=weights)),'improvedViews':sum(r['newMAE']<r['oldMAE'] for r in res),'limits':'Fitted plane and same observed eligibility. Partial coverage reported if not all atlas tiles available; no holdout pixels in fit.'}
 (a.out/'metrics.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='views'},flush=True)
if __name__=='__main__':main()
