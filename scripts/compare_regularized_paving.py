"""Evaluate original versus regularized pavement on whole heldout camera frames.
Same observed support and exact camera projection. Fitted geometry unchanged."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from build_route_native_pavement import plane,project
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('scene',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path);p.add_argument('--size',type=int,default=640);a=p.parse_args();cv2.setNumThreads(2);a.out.mkdir(exist_ok=True,parents=True)
 g=json.load(open(a.scene/'scene-manifest.json'))['pavement'];tiles=[(t,np.array(Image.open(a.scene/t['file']).convert('RGBA')),np.array(Image.open(a.candidate/t['file']).convert('RGBA'))) for t in g['tiles'] if (a.candidate/t['file']).exists()];assert tiles
 N=a.size;f=N/2/np.tan(np.radians(44));xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);res=[]
 with zipfile.ZipFile(a.capture) as z:
  for v in json.load(z.open('poses.json'))['poses']:
   if v['role']!='holdout':continue
   id=v['id'];C=np.array(v['cameraLocalM']);Q=np.array(v['rotationCameraToWorld'])
   if not any(t['boundsXZ'][1]-12<=C[2]<=t['boundsXZ'][3]+12 for t,_,_ in tiles):continue
   lab=np.asarray(Image.open(io.BytesIO(z.read('holdout/'+id+'-labels.png'))));rgb=np.array(Image.open(a.originals/(id+'.jpg')).convert('RGB'))
   dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),np.uint8))
   for heading in [0,90,180,270]:
    hd,pt=np.radians([heading,-55]);front=np.array([np.cos(pt)*np.sin(hd),np.sin(pt),-np.cos(pt)*np.cos(hd)]);right=np.array([np.cos(hd),0,np.sin(hd)]);up=np.cross(right,front)
    rays=front+xx[...,None]*right+yy[...,None]*(-up);dy=rays[...,1];safe=np.where(abs(dy)>1e-7,dy,-1e-7);lam=(plane(C[0],C[2],g)-C[1])/safe
    for _ in range(5):
     X=C[0]+lam*rays[...,0];Z=C[2]+lam*rays[...,2];lam=(plane(X,Z,g)-C[1])/safe
    X=C[0]+lam*rays[...,0];Z=C[2]+lam*rays[...,2];physical=(lam>0)&(lam<15)
    u,w=project(rays@Q,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dynamic=cv2.remap(dyn,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);eligible=np.isin(lbl,[0,1])&(dynamic==0)&physical
    old=np.zeros((N,N,4),np.uint8);new=old.copy()
    for t,o,n in tiles:
     x0,z0,x1,z1=t['boundsXZ'];region=(X>=x0)&(X<x1)&(Z>=z0)&(Z<z1)&physical
     if not region.any():continue
     u=((X-x0)/t['texelM']-.5).astype(np.float32);w=((Z-z0)/t['texelM']-.5).astype(np.float32)
     for p,image in [(old,o),(new,n)]:p[region]=cv2.remap(image,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[region]
    valid=eligible&(old[...,3]>250)&(new[...,3]>250)
    if valid.sum()<1000:continue
    u,w=project(rays@Q,rgb.shape[1],rgb.shape[0]);ref=cv2.remap(rgb,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    err=lambda p:float(np.mean(abs(p[valid,:3].astype(np.float32)-ref[valid]))/255)
    r={'id':id,'heading':heading,'pixels':int(valid.sum()),'oldMAE':err(old),'newMAE':err(new)};res.append(r);print(r,flush=True)
    if len(res)%5==0:
     for tag,img in [('reference',ref),('old',old[:,:,:3]),('regularized',new[:,:,:3])]:Image.fromarray(np.where(valid[...,None],img,115).astype(np.uint8)).save(a.out/f'{id}-{heading}-{tag}.jpg',quality=92)
 report={'views':res,'oldMAE':float(np.average([r['oldMAE'] for r in res],weights=[r['pixels'] for r in res])),'newMAE':float(np.average([r['newMAE'] for r in res],weights=[r['pixels'] for r in res])),'improvedViews':sum(r['newMAE']<r['oldMAE'] for r in res),'limits':'Whole-photo holdout static ground pixels only. Candidate contains explicitly estimated seams and smoothed lighting; not recovered geometry.'}
 (a.out/'report.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='views'},flush=True)
if __name__=='__main__':main()
