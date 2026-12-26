"""Source-private calibrated roof anchor extraction; training views only."""
import json, numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parent
D=ROOT/'west-full-feature-refine-1559'
A=np.load(D/'west-full-corrected-1559-private.npz');C=A['C'];R=A['R']
CAM=json.load(open(D/'camera-list-1559-private.json'))
FILES={q.stem:q for folder in [ROOT/'original-panoramas-1497',ROOT/'original-panoramas-1504']for q in folder.glob('*.jpg')}
IDS=[76,77,78,79,80,81];W=800;H=540;FOCAL=400.
def unit(a):return a/np.linalg.norm(a)
def basis(i):
    f=unit(np.array([245.23,-.5,572.42])-C[i]);r=unit(np.cross(f,[0,1,0]));u=unit(np.cross(r,f));return f,r,u
def make():
    ms=[]
    for i in IDS:
        f,r,u=basis(i);xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5))
        ray=f[None,None,:]+xx[:,:,None]/FOCAL*r+yy[:,:,None]/FOCAL*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);local=ray@R[i]
        p=Image.open(FILES[CAM[i]['id']]);p.draft('RGB',(3840,1920));im=np.asarray(p.convert('RGB'));h,w=im.shape[:2]
        th=np.arctan2(local[...,0],-local[...,2])%(2*np.pi);el=np.arcsin(local[...,1]);mx=(th/(2*np.pi)*w-.5).astype('f4');my=((.5-el/np.pi)*h-.5).astype('f4')
        crop=Image.fromarray(np.stack([map_coordinates(im[:,:,j],np.stack([my,mx]),order=1,mode='wrap')for j in range(3)],axis=-1).astype('uint8'));dr=ImageDraw.Draw(crop)
        for x in range(0,W,50):dr.line((x,0,x,H-1),fill=(45,110,45),width=1);dr.text((x+3,4),str(x),fill='white')
        for y in range(0,H,50):dr.line((0,y,W-1,y),fill=(45,110,45),width=1);dr.text((2,y+4),str(y),fill='white')
        dr.text((300,20),f'capture {i}',fill='yellow');crop.save(P/f'roof-{i}-private.jpg',quality=90)
def fit(obs):
    # calibrated 3D line intersection (least squares, pixel reprojection residual)
    rays=[];centers=[]
    for i,x,y in obs:
        f,r,u=basis(i);v=unit(f+(x+.5-W/2)/FOCAL*r+(H/2-y-.5)/FOCAL*u);rays.append(v);centers.append(C[i])
    mats=np.array([np.eye(3)-np.outer(v,v)for v in rays]);centers=np.array(centers)
    q=np.linalg.solve(mats.sum(axis=0),np.einsum('nij,nj->i',mats,centers))
    errors=[]
    for i,x,y in obs:
        f,r,u=basis(i);d=q-C[i];p=np.array([FOCAL*(d@r)/(d@f)+W/2-.5,H/2-FOCAL*(d@u)/(d@f)-.5]);errors.append(float(np.linalg.norm(p-[x,y])))
    return {'worldXYZ':q.tolist(),'observationCount':len(obs),'pixelErrors':errors,'medianPixelError':float(np.median(errors))}
if __name__=='__main__': make()
