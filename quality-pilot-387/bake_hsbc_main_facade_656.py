"""Bake the actual upper historic facade on its measured window-center plane.
Native training photographs only; preserve a single best corroborated detail
source per texel, rather than average inconsistent window images; no center
portico or foreground occluders. Plane is inferred for broad masonry."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
p=Path('quality-pilot-387/hsbc-front-646');r=json.load(open(p/'portico-fit-647-private.json'));f=json.load(open(p/'facade-window-fit-655-private.json'));C=np.array(r['centerXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);e=f['normalOffsetM']
m={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};W,H=1536,288;n0,n1=-42.5,41.5;y0,y1=4.5,18.8
x=np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5;y=np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5;xx,yy=np.meshgrid(x,y);XZ=C+E*e+N*xx[...,None];X=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
M0=(abs(xx)>10.35)
# Actual image-sourced conservative masks for visible masonry on each train view.
# Exclude foreground trees, street lights, temporary installations and portico.
polys={
135:[[(354,720),(603,701),(603,850),(354,857)],[(812,702),(1134,668),(1134,848),(812,848)]],
160:[[(290,700),(615,700),(615,850),(290,846)],[(841,700),(1210,691),(1210,849),(841,849)]],
190:[[(264,695),(625,711),(625,854),(264,854)],[(848,711),(1146,725),(1146,856),(848,856)]],
220:[[(350,686),(659,707),(659,830),(352,830)],[(827,723),(1025,735),(1025,837),(827,837)]],
250:[[(440,690),(684,719),(684,808),(440,810)],[(802,731),(943,738),(943,809),(802,809)]]}
bad={135:[(455,810,485,855),(494,823,523,855),(1120,700,1150,860)],160:[(591,797,640,861),(1023,799,1067,857)],190:[(352,817,383,861),(825,827,856,858),(1018,817,1057,858)],220:[(683,794,718,842),(946,798,982,840)],250:[(459,775,495,812),(592,789,629,814),(755,788,783,812),(891,785,922,814)]}
def project(P,z):
 q=m[z];cam=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);K=np.array(q['intrinsicsNormalized']);T=(P-cam)@R.T;return (T[...,:2]/T[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
rgb=[];masks=[];scores=[];cal=[]
for z in polys:
 im=np.asarray(Image.open(p/f'view-{z}.jpg').convert('RGB'),dtype='f4')/255;h,w=im.shape[:2];mask=np.zeros((h,w),'u1');cv2.fillPoly(mask,[np.array(q,'i4') for q in polys[z]],255)
 for a0,b0,a1,b1 in bad[z]:mask[b0:b1,a0:a1]=0
 # Residual interpolation between two measured window rows and both flanks.
 old=project(np.array(f['worldM']),z);ob=np.array(f['observations'][str(z)]);res=ob-old
 t=np.clip((xx-f['flankCentersAlongM'][0])/(f['flankCentersAlongM'][1]-f['flankCentersAlongM'][0]),0,1)[...,None]
 v=np.clip((yy-f['middleWindowCenterY'])/f['windowRowSpacingM'],0,1)[...,None];offset=(1-t)*(v*res[0]+(1-v)*res[1])+t*(v*res[2]+(1-v)*res[3])
 uv=project(X,z)+offset;u,vv=uv[...,0].astype('f4'),uv[...,1].astype('f4');col=cv2.remap(im,u,vv,cv2.INTER_CUBIC);mk=(cv2.remap(mask,u,vv,cv2.INTER_NEAREST)>0)&M0
 cam=np.array(m[z]['cameraWorldM']);dist=np.linalg.norm(X-cam,axis=-1);cos=((cam[[0,2]]-XZ)@E)/np.maximum(dist,1)
 # Favor frontal/high-resolution sources; slightly prefer 190 for continuity.
 pr=np.maximum(cos,0)**3/np.maximum(dist,1)**.7*(1.1 if z==190 else 1)
 rgb.append(col);masks.append(mk);scores.append(pr);cal.append(dict(camera=z,validTexels=int(mk.sum()),medianCorrectionPx=float(np.median(np.linalg.norm(res,axis=1)))))
A=np.stack(rgb);M=np.stack(masks);S=np.stack(scores);import warnings
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(M[...,None],A,np.nan),axis=0)
dev=np.mean(abs(A-med[None]),axis=-1);valid=M&(dev<.14);cnt=valid.sum(0)
# exact best image contribution. Penalize image disagreements for sharp overlap.
rank=np.where(valid,S/(1+4*np.nan_to_num(dev,nan=1)),0);idx=rank.argmax(0);chosen=np.take_along_axis(A,idx[None,...,None],0)[0];good=(cnt>=2)&(M0)
# A light regularization only at genuine image transitions: no average of unaligned masks.
kernel=np.ones((3,3),'u1');border=cv2.morphologyEx(idx.astype('u1'),cv2.MORPH_GRADIENT,kernel)>0;chosen=np.where((border&good)[...,None],.80*chosen+.20*np.nan_to_num(med),chosen);alpha=np.clip(cv2.distanceTransform(good.astype('u1'),cv2.DIST_L2,3)/4,0,1)
rgba=np.concatenate([np.clip(chosen,0,1),alpha[...,None]],-1);Image.fromarray((rgba*255).astype('u1'),'RGBA').save(p/'main-facade-656-rgba.png')
report={'normalOffsetM':e,'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'resolution':[W,H],'nativeSourceCalibration':cal,'corroboratedTexels':int(good.sum()),'corroboratedAreaM2':float(good.mean()*(n1-n0)*(y1-y0)),'eligibleFlankTexels':int(M0.sum()),'coverage':float(good.sum()/M0.sum()),'selectedSourceTexels':{str(k):int(((idx==i)&good).sum()) for i,k in enumerate(polys)},'limits':'Measured plane from four flanking window axes, broad masonry inferred; selected cross-supported actual dusk colors and source-specific small measured corrections. Unseen areas remain transparent.'}
(p/'main-facade-656-report-private.json').write_text(json.dumps(report,indent=2));print(report)
