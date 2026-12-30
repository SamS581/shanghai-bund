"""Training-only physical footprint wall colors; explicit unobserved lower/backing.
Fixed independent source color comparison; not native actual."""
import json,zipfile,io,math,collections,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((P/'left-skyline-mapped-roof-fit-private.json').open())
C=[q for q in D['candidates'] if q['selectedForNativeAudit']];assert len(C)==1
q=C[0];xy=np.array(q['ring'])
if np.sum(xy[:,0]*np.roll(xy[:,1],-1)-np.roll(xy[:,0],-1)*xy[:,1])<0:xy=xy[::-1]
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
def load(role):
 out=[]
 for cam in json.load((R/f'original-corridor-middle-pudong-{role}-cameras-private.json').open()):
  row=cam['row'];p=poses[row];assert cam['part']==role==p['role'];im=np.asarray(Image.open(R/f'original-corridor-middle-pudong-{row}-{role}-source-private.jpg').convert('RGB'),float)/255
  sem=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))))
  out.append((cam,p,im,sem))
 return out
train=load('train')
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def selfvisible(world,cam,own):
 ray=world[...,:2]-cam[:2];ok=np.ones(ray.shape[:-1],bool)
 for j,(a,b) in enumerate(zip(xy,np.roll(xy,-1,axis=0))):
  if j==own:continue
  v=b-a;det=cross(ray,v);good=abs(det)>1e-9
  t=np.divide(cross(a-cam[:2],v),det,out=np.zeros_like(det),where=good)
  u=np.divide(cross(a-cam[:2],ray),det,out=np.zeros_like(det),where=good)
  ok &= ~(good&(t>.0001)&(t<.999)&(u>0)&(u<1))
 return ok
def samples(world,own,normal,records):
 colors=[];gates=[]
 for cam,p,im,sem in records:
  O=B@np.asarray(cam['cameraLocalM']);A=np.array(cam['cameraFrame']);v=(world-O)@B@A.T
  pix=np.asarray(cam['principal'])+cam['focalPx']*v[...,:2]/v[...,2:];h,w=im.shape[:2]
  cords=np.array([pix[...,1]-.5,pix[...,0]-.5])
  c=np.stack([map_coordinates(im[...,k],cords,order=1,mode='constant',cval=0) for k in range(3)],-1)
  # Semantic class corroboration in same actual original frame, not guessed image categories.
  srcworld=world[...,[0,2,1]]*[1,1,-1];ray=srcworld-np.asarray(p['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=dist[...,None];l=ray@np.asarray(p['rotationCameraToWorld'])
  theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));lh,lw=sem.shape
  mask=sem[np.clip((.5-e/np.pi)*lh,0,lh-1).astype(int),(((theta/(2*np.pi)+.5)%1)*lw).astype(int)]
  direction=O[:2]-world[...,:2];facing=np.sum(direction*normal,axis=-1)/np.linalg.norm(direction,axis=-1)>.20
  gate=facing&selfvisible(world,O,own)&(v[...,2]>100)&(pix[...,0]>1)&(pix[...,0]<w-2)&(pix[...,1]>1)&(pix[...,1]<h-2)&np.isin(mask,(2,6))&~((c[...,0]>.92)&(c[...,1]>.82)&(c[...,2]<.8))
  colors.append(c);gates.append(gate)
 return np.array(colors),np.array(gates)
faces=[];prep=[]
for i,(a,b) in enumerate(zip(xy,np.roll(xy,-1,axis=0))):
 length=float(np.linalg.norm(b-a))
 if length<4:continue
 normal=np.array([b[1]-a[1],a[0]-b[0]])/length
 nx=int(np.clip(np.ceil(length*.6),12,64));ny=64
 xx,yy=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny)
 bottom=q['baseZ']+.25*q['heightM'];top=q['roofZ'];world=np.empty((ny,nx,3));world[...,:2]=a+xx[...,None]*(b-a);world[...,2]=top-yy*(top-bottom)
 colors,gate=samples(world,i,normal,train)
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(gate[...,None],colors,np.nan),axis=0)
 agreement=gate&(np.mean(abs(colors-med),axis=-1)<.085)
 valid=agreement.sum(0)>=3;ot=int(valid.sum())
 if ot<.35*valid.size or ot<80:continue
 # Source-trained texture retains real sampled detail. Unknown portions remain explicit flat median.
 med=np.nanmedian(np.where(agreement[...,None],colors,np.nan),axis=0)
 color=np.median(med[valid],axis=0);texture=np.where(valid[...,None],med,color)
 rec=dict(faceIndex=i,widthM=length,texelCount=int(valid.size),strictCorroboratedTexels=ot,strictCoverage=float(valid.mean()),sourceMedianRGB=color.tolist(),zRangeM=[bottom,top],pixelResolution=[nx,ny])
 prep.append((rec,world,normal,texture,valid))
 print('training face',i,round(length,1),ot,'strict',round(valid.mean(),2),flush=True)
# Source texture frozen before loading held images.
hold=load('holdout')
for rec,world,normal,texture,valid in prep:
 i=rec['faceIndex'];colors,gate=samples(world,i,normal,hold);flat=np.array(rec['sourceMedianRGB']);rows=[]
 for (cam,p,im,sem),c,g in zip(hold,colors,gate):
  ok=g&valid
  if ok.sum()<40:continue
  flatmae=float(abs(c[ok]-flat).mean());txmae=float(abs(c[ok]-texture[ok]).mean())
  rows.append(dict(row=cam['row'],pixels=int(ok.sum()),flatMAE=flatmae,textureMAE=txmae))
 rec['heldout']=rows;rec['heldPass']=len(rows)>=3 and sum(r['textureMAE']<r['flatMAE'] for r in rows)>=3 and sum(r['textureMAE'] for r in rows)<sum(r['flatMAE'] for r in rows)*.95
 stem=f'mapped-roof-source-face-{i}'
 Image.fromarray(np.uint8(np.clip(texture*255,0,255))).save(P/(stem+'-texture-private.png'))
 Image.fromarray(np.uint8(valid*255)).save(P/(stem+'-support-private.png'))
 rec['texture']=stem+'-texture-private.png';rec['mask']=stem+'-support-private.png';faces.append(rec);print('held face',i,len(rows),rec['heldPass'],flush=True)
report=dict(candidateFootprintAreaM2=q['footprintAreaM2'],candidateHeightM=q['heightM'],trainingQualifiedFaces=len(faces),heldQualifiedFaces=sum(f['heldPass'] for f in faces),strictSupportedTexels=sum(f['strictCorroboratedTexels'] for f in faces if f['heldPass']),limits='Only separately supported upper 75% wall colors sampled from >=3 source training cameras, qualified independent held color against flat source median, actual hidden lower/backing unknown; no native scene edit or actual.')
(P/'mapped-roof-source-facades-private.json').write_text(json.dumps(dict(report=report,ring=xy.tolist(),baseZ=q['baseZ'],roofZ=q['roofZ'],faces=faces),indent=2));print(json.dumps(report,indent=2))
