from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
OUT=Path(__file__).resolve().parent;P=OUT.parent;D=P/'west-full-feature-refine-1559';A=np.load(D/'west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(D/'camera-list-1559-private.json'));files={q.stem:q for f in [P/'original-panoramas-1497',P/'original-panoramas-1504'] for q in f.glob('*.jpg')}
W,H,F=1000,680,475;T=np.array([166.,-3.,510.])
def unit(v):return v/np.linalg.norm(v)
def basis(i):
 f=unit(T-C[i]);rr=unit(np.cross(f,[0,1,0]));u=np.cross(rr,f);return f,rr,u
def project(i,q):
 f,r,u=basis(i);d=q-C[i];return np.array([F*(d@r)/(d@f)+W/2-.5,H/2-F*(d@u)/(d@f)-.5])
def make():
 xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5));ids=[60,62,64,65,66,68,69,70,71,72,73,74,75]
 for i in ids:
  f,rr,u=basis(i);ray=f+xx[:,:,None]/F*rr+yy[:,:,None]/F*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);local=ray@R[i];im=Image.open(files[cam[i]['id']]);im.draft('RGB',(3840,1920));im=np.asarray(im.convert('RGB'));h,w=im.shape[:2];th=np.arctan2(local[...,0],-local[...,2])%(2*np.pi);el=np.arcsin(local[...,1]);mx=th/(2*np.pi)*w-.5;my=(.5-el/np.pi)*h-.5
  crop=Image.fromarray(np.stack([map_coordinates(im[:,:,k],[my,mx],order=1,mode='wrap')for k in range(3)],axis=-1).astype('uint8'));dr=ImageDraw.Draw(crop)
  for x in range(0,W,50):dr.line((x,0,x,H-1),fill=(40,90,50));dr.text((x+2,6),str(x),fill='white')
  for y in range(0,H,50):dr.line((0,y,W-1,y),fill=(40,90,50));dr.text((2,y+4),str(y),fill='white')
  dr.text((250,24),f'capture {i}',fill='yellow');crop.save(OUT/f'ground-{i}-private.jpg',quality=91)
if __name__=='__main__':make()
