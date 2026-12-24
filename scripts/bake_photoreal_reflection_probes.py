"""Bake physically positioned, mirrored-camera distant skyline reflection probes
from the same 3D field used in the walkthrough. No generated photo, no heldout
capture used. Water roughness and the plane height remain estimated."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as base

def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('far',type=Path);p.add_argument('out',type=Path);p.add_argument('--stations',type=int,default=6);p.add_argument('--side',type=int,default=640);p.add_argument('--mode',choices=['day','night','both'],default='both');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1);torch.set_num_threads(4);S=a.side
 m=json.load(open(a.scene/'scene-manifest.json'));O=np.array(m['splat']['sceneOriginM']);path=np.array(m['splat']['routePointsM']);ix=np.linspace(0,len(path)-1,a.stations).round().astype(int)
 N,H=1024,512;uu,vv=np.meshgrid((np.arange(N,dtype=np.float32)+.5)/N,(np.arange(H,dtype=np.float32)+.5)/H);az=uu*2*np.pi;el=(.5-vv)*np.pi;ray=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1)
 fov=100.;f=S/2/np.tan(np.deg2rad(fov/2));K=np.array([[f,0,S/2-.5],[0,f,S/2-.5],[0,0,1]],np.float32);bg=np.array([.42,.44,.47],np.float32);report={}
 for mode in (['day','night'] if a.mode=='both' else [a.mode]):
  d,_=base.load(a.far/mode/'far-completed.npz','cpu');res=[]
  for j in ix:
   cam=path[j].copy();cam[1]=-11.2-cam[1];C=cam-O
   rgbSum=np.zeros((H,N,3),np.float32);aSum=np.zeros((H,N),np.float32);weight=np.zeros((H,N),np.float32)
   for heading in [20,80,140]:
    h=np.deg2rad(heading);p0=np.deg2rad(15);forward=np.array([np.sin(h)*np.cos(p0),np.sin(p0),-np.cos(h)*np.cos(p0)]);right=np.array([np.cos(h),0,np.sin(h)]);up=np.cross(right,forward);R=np.stack([right,-up,forward]).astype(np.float32)
    V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=-R@C
    with torch.no_grad():im,tr,_=base.render(d,('reflection-probe',V,K,None,None,{}),S,'cpu','cpu',2)
    alpha=1-tr.numpy();premult=im.numpy()-tr.numpy()[...,None]*bg;pc=ray@R.T;z=pc[...,2];uv=pc[...,:2]/np.maximum(z[...,None],1e-5)*f+(S/2-.5);w=np.clip((z-.45)/.45,0,1);inside=(z>0)&(uv[...,0]>1)&(uv[...,0]<S-2)&(uv[...,1]>1)&(uv[...,1]<S-2)&(el>=-.035);w*=inside
    u=uv[...,0].astype(np.float32);v=uv[...,1].astype(np.float32);pa=cv2.remap(alpha,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);pr=cv2.remap(premult,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    weight+=w;aSum+=pa*w;rgbSum+=pr*w[...,None]
   opacity=aSum/np.maximum(weight,1e-6);rgb=rgbSum/np.maximum(aSum[...,None],1e-6)
   # Leave sky transparent. Shifted virtual camera generates real far-body
   # spatial relationships; surface roughness will be applied at render time.
   rgba=np.dstack([np.clip(rgb,0,1),np.clip(opacity,0,1)]);name=f'{mode}-reflection-{int(j):03}.webp';Image.fromarray(np.uint8(rgba*255+.5)).save(a.out/name,lossless=True,method=3)
   res.append({'stationIndex':int(j),'cameraWorldM':path[j].tolist(),'virtualCameraWorldM':cam.tolist(),'file':name,'opaqueCoverage':float(np.mean(opacity>.5))});print(mode,res[-1],flush=True)
  report[mode]={'probes':res,'planeY':-5.6,'limits':'Mirrored virtual-camera rendering of learned far field. Alternate-mode field contains locally measured and inferred colors. Reflections are simulated, not direct observed water.'}
 (a.out/'reflection-probes.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
