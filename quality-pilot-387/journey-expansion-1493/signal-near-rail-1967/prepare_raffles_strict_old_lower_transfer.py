"""Separate source-only lower-band transfer: sample requalified strict old
CP1274 source atlas only via physical new-wall-to-old-front ray intersection,
actual training photo static/occlusion/direct-color corroboration. No direct
CP1336 rejected texture, no inferred fill, no geometry/light change."""
import json,zipfile,io,warnings,numpy as np,hashlib
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,binary_opening
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);D=json.load((P/'named-raffles-towers-frozen-private.json').open());U=json.load((P/'named-raffles-source-facades-private.json').open());polys={k:np.array(v)for k,v in U['polys'].items()};Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];old={a['name']:a for a in json.load((R/'original-corridor-middle-left-pair-solid-anchor-prep-private.json').open())};S=json.load((P/'raffles-old-requalified-strict-private.json').open());oldtex={};oldmask={}
for r in S['faces']:
 n=r['oldName'];f=P/f'raffles-old-{n}-requalified-strict-private.png';assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256'];a=R/old[n]['atlas'];assert hashlib.sha256(a.read_bytes()).hexdigest()==r['atlasSHA256'];oldtex[n]=np.asarray(Image.open(a).convert('RGB'))/255.;oldmask[n]=np.asarray(Image.open(f))==255
marks=json.load((P/'wide-roof-recurring-landmarks-train-private.json').open())['targets'];cuts=json.load((P/'named-raffles-lower-training-cuts-private.json').open())['stops']
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def visible(world,O,name,own):
 ray=world[...,:2]-O[:2];ok=np.ones(ray.shape[:-1],bool)
 for other,xy in polys.items():
  for j,(a,b)in enumerate(zip(xy,np.roll(xy,-1,axis=0))):
   if other==name and j==own:continue
   v=b-a;det=cross(ray,v);good=abs(det)>1e-9;t=np.divide(cross(a-O[:2],v),det,out=np.zeros_like(det),where=good);u=np.divide(cross(a-O[:2],ray),det,out=np.zeros_like(det),where=good);z=O[2]+t*(world[...,2]-O[2]);tt=D['towers'][other];ok&=~(good&(t>.0001)&(t<.999)&(u>0)&(u<1)&(z>=tt['baseZ'])&(z<=tt['roofZ']))
 return ok
def transfer(world,O,name):
 side='west'if name=='twin_left'else'east';v=np.array(old[side]['vertices']);a=v[1]-v[0];b=v[3]-v[0];n=np.cross(a,b);n/=np.linalg.norm(n);ray=world-O;den=ray@n;safe=abs(den)>1e-8;t=np.divide((v[0]-O)@n,den,out=np.zeros_like(den),where=safe);p=O+ray*t[...,None];u=((p-v[0])@a)/(a@a);w=((p-v[0])@b)/(b@b);im=oldtex[side];m=oldmask[side];H,W=m.shape;coords=[(1-w)*H-.5,u*W-.5];col=np.stack([map_coordinates(im[...,i],coords,order=1,mode='nearest')for i in range(3)],-1);g=safe&(t>0)&(u>0)&(u<1)&(w>0)&(w<1)&(map_coordinates(m.astype(float),coords,order=1,mode='constant',cval=0)>.999);return col,g
def source_sample(world,name,own,normal,cam,im,sem,mark,stop):
 p=poses[cam['row']];O=B@np.asarray(cam['cameraLocalM']);A=np.asarray(cam['cameraFrame']);v=(world-O)@B@A.T;pix=np.asarray(cam['principal'])+cam['focalPx']*v[...,:2]/v[...,2:];h,w=im.shape[:2];rgb=np.stack([map_coordinates(im[...,k],[pix[...,1]-.5,pix[...,0]-.5],order=1,mode='constant',cval=0)for k in range(3)],-1);ray=world-O;ray/=np.linalg.norm(ray,axis=-1)[...,None];l=ray@B@np.asarray(p['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));lh,lw=sem.shape;lab=sem[np.clip((.5-e/np.pi)*lh,0,lh-1).astype(int),(((theta/(2*np.pi)+.5)%1)*lw).astype(int)];d=O[:2]-world[...,:2];facing=(d*normal).sum(-1)/np.linalg.norm(d,axis=-1)>.20;m=np.asarray(mark);x=pix[...,0];y=pix[...,1];inside=(x>m[0,0]+3)&(x<m[1,0]-3)&(y>m[:,1].max()+4)&(y<stop);g=facing&visible(world,O,name,own)&(v[...,2]>100)&(x>1)&(x<w-2)&(y>1)&(y<h-2)&inside&np.isin(lab,(2,6));return rgb,g

def worldgrid(name,i,nx,ny,bottom,top):
 ring=polys[name];a=ring[i];b=ring[(i+1)%len(ring)];xx,yy=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny);w=np.empty((ny,nx,3));w[...,:2]=a+xx[...,None]*(b-a);w[...,2]=top-yy*(top-bottom);normal=np.array([b[1]-a[1],a[0]-b[0]])/np.linalg.norm(b-a);return w,normal
if __name__=='__main__':
 C=json.load((R/'original-corridor-middle-low-context-train-cameras-private.json').open());train=[]
 for c in C:
  p=poses[c['row']];assert p['role']=='train';im=np.asarray(Image.open(R/f'original-corridor-middle-low-context-{c["row"]}-train-source-private.jpg').convert('RGB'))/255.;sem=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{p["id"]}-labels.png'))));train.append((c,im,sem))
 out=[]
 for topface in U['faces']:
  if not topface['heldPass']:continue
  name=topface['tower'];i=topface['faceIndex'];nx,ny=topface['resolution'];bottom=D['towers'][name]['roofZ']-200;top=bottom+100;w,normal=worldgrid(name,i,nx,ny,bottom,top);cols=[];gates=[]
  for c,im,sem in train:
   row=str(c['row']);O=B@np.asarray(c['cameraLocalM']);rgb,g=source_sample(w,name,i,normal,c,im,sem,marks[name][row],cuts[name][row]);tr,rt=transfer(w,O,name);g&=rt&(np.mean(abs(tr-rgb),axis=-1)<.10);cols.append(tr);gates.append(g)
  A=np.asarray(cols);K=np.asarray(gates)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(np.where(K[...,None],A,np.nan),axis=0)
  agree=K&(np.mean(abs(A-med[None,...]),axis=-1)<.085);count=agree.sum(0);strict=binary_opening(count>=3,structure=np.ones((3,3)));rgb=np.sum(np.where(agree[...,None],A,0),axis=0)/np.maximum(count[...,None],1);rgba=np.zeros((ny,nx,4),np.uint8);rgba[...,:3]=np.round(np.clip(rgb,0,1)*255).astype(np.uint8);rgba[...,3]=strict.astype(np.uint8)*255;stem=f'raffles-strict-old-transfer-{name}-face-{i}';f=P/(stem+'-private.png');Image.fromarray(rgba).save(f);rec=dict(tower=name,faceIndex=i,resolution=[nx,ny],zRange=[bottom,top],strictTexels=int(strict.sum()),strictCoverage=float(strict.mean()),medianAgreeingCameras=float(np.median(count[strict]))if strict.any()else 0,texture=f.name,textureSha=hashlib.sha256(f.read_bytes()).hexdigest(),passedTraining=bool(strict.sum()>=150 and strict.mean()>=.20));out.append(rec);print(rec,flush=True)
 G=dict(faces=out,gate=dict(freshHeldRows=[33,53,61,95,117,132],minHeldEligibleViews=4,minHeldTexelsPerFaceRow=40,minImprovedRows=4,minWeightedRelativeFlatImprovement=.15,maxPerHeldRelativeFlatRegression=.03,maxWeightedRelativeOldStrictTransferRegression=.05),limits='Strict old exact atlas transfer via current named surface physical source ray intersection; direct actual training texture/semantic/occlusion and ≥3 agreeing camera transfer colors. No CP1336 prior rejected texture or unsupported fill. Fresh held source test before actual implementation. Lower 100m band only, other lowest region remains inferred.')
 (P/'raffles-strict-old-lower-transfer-frozen-private.json').write_text(json.dumps(G,indent=2));print(hashlib.sha256((P/'raffles-strict-old-lower-transfer-frozen-private.json').read_bytes()).hexdigest())
