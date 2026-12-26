"""Actual native appearance-reserve comparison in a fixed supported-ground
mask and translated walking-eye views. Existing reference masks reused.
Evaluate RGB and grain, plus fixed local area, no candidate-dependent mask."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');base=p/'north-context-1016/active-day-1104/original-granite-1336';r=base/'refs-1340';d=base/'actual-1385';rows=[];proof=Image.new('RGB',(2560,1640),'#222');dr=ImageDraw.Draw(proof);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];V=json.load(open('private-day-holdout/manifest.json'))['views'];F=json.load(open(p/'day-pose-1138/poses-1138-private.json'))
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def grain(A,mask):
 L=A@np.array([.2126,.7152,.0722]);sm=cv2.GaussianBlur(L,(0,0),2.0);rel=L/np.maximum(sm,.08)-1;M=cv2.erode(mask.astype('u1'),np.ones((11,11),'u1'))>0;return float(np.std(rel[M])) if M.sum()>100 else None
for i,q in enumerate(json.load(open(r/'refs-private.json'))):
 k=q['case'];variants=['base','rectangle','rect-stripes']+(['rect-calibrated'] if (d/(k+'-rect-calibrated-oidn.png')).exists() else []);fs=[r/(k+'-ref.png')]+[d/(k+'-'+v+'-oidn.png') for v in variants]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];W,H=ims[0].size;assert all(abs(im.width-W)<=1 and abs(im.height-H)<=1 for im in ims);w=min(im.width for im in ims);h=min(im.height for im in ims);A=[np.asarray(im.crop((0,0,w,h)),'f4')/255 for im in ims];row={'case':k,'actual':True,'regions':{}}
 j=q['sourceIndex'];t=V[j];assert t['role']=='holdout';K=np.array(t['K']);C=np.array(F[str(j)]['cameraWorldM']);qw,qx,qy,qz=F[str(j)]['quatWXYZ'];R0=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();x0,y0,_,_=q['cropNativePx'];Y,X=np.mgrid[:h,:w];ray=np.stack([(X+x0+.5-K[0,2])/K[0,0],(Y+y0+.5-K[1,2])/K[1,1],np.ones((h,w))],-1)@R0;dt=(C[1]-gy(C[0],C[2]))/np.maximum(-ray[...,1],.02)
 for m in range(4):
  xyz=C+ray*dt[...,None];dt=(C[1]-gy(xyz[...,0],xyz[...,2]))/np.maximum(-ray[...,1],.02)
 xyz=C+ray*dt[...,None];local=(xyz[...,0]>12)&(xyz[...,0]<28)&(xyz[...,2]>110)&(xyz[...,2]<123)&(ray[...,1]<-.02)
 for n in ['whole','light','dark','local']:
  f='whole' if n=='local' else n;M=np.asarray(Image.open(r/(k+'-'+f+'-mask.png')))[:h,:w]>0
  if n=='local':M&=local
  if M.sum()<100:continue
  refgrain=grain(A[0],M);row['regions'][n]={'pixels':int(M.sum()),'sourceRelativeHighpassRMS':refgrain,'variants':{v:{'MAE':float(abs(z[M]-A[0][M]).mean()),'relativeHighpassRMS':grain(z,M),'grainRMSAbsDeviation':None if refgrain is None or grain(z,M) is None else abs(grain(z,M)-refgrain),'regionRGBMean':z[M].mean(0).tolist()} for v,z in zip(variants,A[1:])}}
 for j,im in enumerate(ims):
  im.thumbnail((512,384));proof.paste(im,(512*j,410*i));dr.text((512*j+3,410*i+386),k+' '+['native source','previous surface','rectangular joint material','rectangular joint + measured stripes','calibrated source radiance palette'][j],fill='white')
 rows.append(row);print(row,flush=True)
for i,k in enumerate(['walk-north','walk-side'],2):
 variants=['base','rect-stripes']+(['rect-calibrated'] if (d/(k+'-rect-calibrated-oidn.png')).exists() else []);fs=[d/(k+'-'+v+'-oidn.png') for v in variants]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];A=[np.asarray(z,'f4')/255 for z in ims];rows.append({'case':k,'actual':True,'walkingEye':True,'meanAbsChange':float(abs(A[1]-A[0]).mean())})
 for j,im in enumerate(ims):
  im.thumbnail((850,384));proof.paste(im,(850*j,410*i));dr.text((850*j+3,410*i+386),k+' '+['previous physical walk','measured local joint candidate','calibrated source palette'][j],fill='white')
proof.save(d/'comparison-1385-private.jpg',quality=94);(d/'evaluation-1385-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual independent camera crops and translated walking renders. Fixed regions inherited from 1340; local geometric mask predeclared by measured support. Approximate fixed grid phase and material lighting.'},indent=2))
