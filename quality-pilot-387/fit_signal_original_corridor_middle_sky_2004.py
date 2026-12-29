"""Fit source-only smooth directional dusk sky. Every training panorama is
sampled independently; whole-photo reserve labels are used only for evaluation.
No panorama or source texture is copied into rendering."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def samples(i):
    q=P[i];labels=np.asarray(Image.open(io.BytesIO(Z.read(f"{q['role']}/{q['id']}-labels.png"))));h,w=labels.shape
    im=np.asarray(Image.open(io.BytesIO(Z.read(f"{q['role']}/{q['id']}-rgb.webp"))).convert('RGB').resize((w,h),Image.Resampling.BILINEAR),np.float32)/255
    valid=binary_erosion(labels==10,iterations=6);yy,xx=np.where(valid[::8,::8]);yy*=8;xx*=8
    a=((xx+.5)/w-.5)*2*np.pi;e=(.5-(yy+.5)/h)*np.pi;z=np.stack([-np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],-1)
    d=z@np.asarray(q['rotationCameraToWorld']).T@B.T
    v=im[yy,xx];ok=(d[:,2]>.01)&(v.min(1)>.25)&(v.max(1)-v.min(1)<.45)
    return d[ok],v[ok]
def basis(d):
    x,y,z=d.T;return np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-y*y,z*z,x*(1-z)**2,y*(1-z)**2],-1)
train=[68,70,73,76,78,80,83,87,89,91,93,96,98];assert all(P[i]['role']=='train' for i in train)
X=[];Y=[]
for i in train:
    d,v=samples(i);X.append(basis(d));Y.append(v);print('train',i,len(v),flush=True)
X=np.concatenate(X);Y=np.concatenate(Y)
coef=np.linalg.lstsq(X,Y,rcond=None)[0];pred=np.clip(X@coef,0,1)
for _ in range(4):
    d=np.mean(abs(pred-Y),1);w=1/np.maximum(d,.018);coef=np.linalg.lstsq(X*w[:,None]**.5,Y*w[:,None]**.5,rcond=None)[0];pred=np.clip(X@coef,0,1)
res=[];flat=np.median(Y,0);prior=np.asarray(json.load(open(R/'original-corridor-dusk-sky-fit-private.json'))['coefficients'])
for i in (72,79,85,92,95):
    assert P[i]['role']=='holdout';d,v=samples(i);p=np.clip(basis(d)@coef,0,1);a=float(np.mean(abs(v-np.clip(basis(d)@prior,0,1))));b=float(np.mean(abs(v-p)));res.append(dict(row=i,samples=len(d),priorDirectionalFitError=a,localFitError=b,reduction=1-b/a));print(res[-1],flush=True)
# Directional fitted sky, bottom hemisphere capped at horizon only for
# water/background trial; preserve prior environmental diffuse lighting.
w,h=512,256;xx,yy=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5)
az=(xx/w-.5)*2*np.pi;e=np.maximum((.5-yy/h)*np.pi,0)
dirs=np.stack([np.cos(az)*np.cos(e),np.sin(az)*np.cos(e),np.sin(e)],-1)
rgb=np.clip(basis(dirs.reshape(-1,3))@coef,0,1).reshape(h,w,3)
Image.fromarray(np.uint8(rgb*255)).save(R/'original-corridor-middle-dusk-sky-fit-private.png')
out=dict(trainingFrames=len(train),trainingSamples=len(Y),flatMedian=flat.tolist(),coefficients=coef.tolist(),reserved=res,limits='Middle-region training-only directional color approximation to dusk sky; compared with prior fit on separate whole-photo holds; not selected until actual matched render; not an HDR lighting calibration, clouds or time-specific day/night solution.')
(R/'original-corridor-middle-dusk-sky-fit-private.json').write_text(json.dumps(out,indent=2));print('train samples',len(Y),flush=True)
