"""Sample upper native surfaces only on individually marked tower interior.
Official-height, map-footprint and camera never adjusted. Cross-tower and self-occlusion
are honored. Actual source colors are baked camera appearance, not material lighting."""
import json,zipfile,io,warnings,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((P/'named-raffles-towers-frozen-private.json').open())
traincuts=json.load((P/'named-raffles-lower-training-cuts-private.json').open())['stops'];cuts={'train':traincuts}

marks={role:json.load((P/path).open())['targets'] for role,path in [('train','wide-roof-recurring-landmarks-train-private.json'),('holdout','named-raffles-roof-held-marks-private.json')]}
polys={}
for name,t in D['towers'].items():
 xy=np.array(t['footprint'])
 if np.sum(xy[:,0]*np.roll(xy[:,1],-1)-np.roll(xy[:,0],-1)*xy[:,1])<0:xy=xy[::-1]
 polys[name]=xy
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
def load(role):
 out=[]
 for cam in json.load((R/f'original-corridor-middle-low-context-{role}-cameras-private.json').open()):
  row=cam['row'];p=poses[row];assert cam['part']==role==p['role']
  im=np.asarray(Image.open(R/f'original-corridor-middle-low-context-{row}-{role}-source-private.jpg').convert('RGB'),float)/255
  sem=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))))
  out.append((cam,p,im,sem))
 return out
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def visible(world,O,name,own):
 ray=world[...,:2]-O[:2];ok=np.ones(ray.shape[:-1],bool)
 for other,xy in polys.items():
  for j,(a,b) in enumerate(zip(xy,np.roll(xy,-1,axis=0))):
   if other==name and j==own:continue
   v=b-a;det=cross(ray,v);good=abs(det)>1e-9
   t=np.divide(cross(a-O[:2],v),det,out=np.zeros_like(det),where=good)
   u=np.divide(cross(a-O[:2],ray),det,out=np.zeros_like(det),where=good)
   z=O[2]+t*(world[...,2]-O[2]);tt=D['towers'][other]
   ok &= ~(good&(t>.0001)&(t<.999)&(u>0)&(u<1)&(z>=tt['baseZ'])&(z<=tt['roofZ']))
 return ok
def sample(world,name,own,normal,records,role):
 colors=[];gates=[]
 for cam,p,im,sem in records:
  O=B@np.asarray(cam['cameraLocalM']);A=np.array(cam['cameraFrame']);v=(world-O)@B@A.T;pix=np.asarray(cam['principal'])+cam['focalPx']*v[...,:2]/v[...,2:];h,w=im.shape[:2]
  c=np.stack([map_coordinates(im[...,k],[pix[...,1]-.5,pix[...,0]-.5],order=1,mode='constant',cval=0)for k in range(3)],-1)
  srcworld=world[...,[0,2,1]]*[1,1,-1];ray=srcworld-np.asarray(p['cameraLocalM']);ray/=np.linalg.norm(ray,axis=-1)[...,None];l=ray@np.asarray(p['rotationCameraToWorld'])
  theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));lh,lw=sem.shape
  mask=sem[np.clip((.5-e/np.pi)*lh,0,lh-1).astype(int),(((theta/(2*np.pi)+.5)%1)*lw).astype(int)]
  d=O[:2]-world[...,:2];facing=np.sum(d*normal,axis=-1)/np.linalg.norm(d,axis=-1)>.20
  m=np.asarray(marks[role][name][str(cam['row'])])
  # Erode the actual manually identified roof span by 3 px and keep above lower context.
  x=pix[...,0];y=pix[...,1];inside=(x>m[0,0]+3)&(x<m[1,0]-3)&(y>m[:,1].max()+4)&(y<cuts[role][name][str(cam['row'])])
  gate=facing&visible(world,O,name,own)&(v[...,2]>100)&(x>1)&(x<w-2)&(y>1)&(y<h-2)&inside&np.isin(mask,(2,6))
  colors.append(c);gates.append(gate)
 return np.array(colors),np.array(gates)
train=load('train');pre=[]
for name,xy in polys.items():
 t=D['towers'][name]
 for i,(a,b) in enumerate(zip(xy,np.roll(xy,-1,axis=0))):
  L=float(np.linalg.norm(b-a))
  if L<4:continue
  normal=np.array([b[1]-a[1],a[0]-b[0]])/L
  nx=int(np.clip(np.ceil(L*.65),12,64));ny=96
  xx,yy=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny)
  bottom=t['roofZ']-200;top=t['roofZ']-100;w=np.empty((ny,nx,3));w[...,:2]=a+xx[...,None]*(b-a);w[...,2]=top-yy*(top-bottom)
  col,gate=sample(w,name,i,normal,train,'train')
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(np.where(gate[...,None],col,np.nan),axis=0)
   agree=gate&(np.mean(abs(col-med),axis=-1)<.10);valid=agree.sum(0)>=3
   med=np.nanmedian(np.where(agree[...,None],col,np.nan),axis=0)
  if valid.sum()<100 or valid.mean()<.20:continue
  flat=np.median(med[valid],axis=0);tex=np.where(valid[...,None],med,flat)
  rec=dict(tower=name,faceIndex=i,widthM=L,validTexels=int(valid.sum()),coverage=float(valid.mean()),resolution=[nx,ny],zRange=[bottom,top],flatRGB=flat.tolist())
  pre.append((rec,w,normal,tex,valid))
  print('train',name,i,int(valid.sum()),round(valid.mean(),2),flush=True)
print('training texture frozen, source faces',len(pre),flush=True)
# Write exact training texture masks before reading independent held lower cuts.
for rec,w,normal,tex,valid in pre:
 stem=f'raffles-lower-{rec["tower"]}-face-{rec["faceIndex"]}'
 Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(P/(stem+'-texture-private.png'))
 Image.fromarray(np.uint8(valid*255)).save(P/(stem+'-support-private.png'))
(P/'named-raffles-lower-training-frozen-private.json').write_text(json.dumps([r for r,*_ in pre],indent=2))
if not (P/'named-raffles-lower-held-cuts-private.json').exists():raise SystemExit(0)
cuts['holdout']=json.load((P/'named-raffles-lower-held-cuts-private.json').open())['stops']
hold=load('holdout');out=[]
for r,w,normal,tex,valid in pre:
 name=r['tower'];i=r['faceIndex'];col,gate=sample(w,name,i,normal,hold,'holdout');flat=np.array(r['flatRGB']);rows=[]
 for (cam,_,_,_),c,g in zip(hold,col,gate):
  ok=g&valid
  if ok.sum()<40:continue
  rows.append(dict(row=cam['row'],count=int(ok.sum()),flatMAE=float(abs(c[ok]-flat).mean()),textureMAE=float(abs(c[ok]-tex[ok]).mean())))
 r['held']=rows;r['heldPass']=len(rows)>=3 and sum(q['textureMAE']<q['flatMAE']for q in rows)>=3 and sum(q['textureMAE']*q['count']for q in rows)<.95*sum(q['flatMAE']*q['count']for q in rows)
 stem=f'raffles-lower-{name}-face-{i}';r['texture']=stem+'-texture-private.png';r['mask']=stem+'-support-private.png'
 Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(P/r['texture']);Image.fromarray(np.uint8(valid*255)).save(P/r['mask']);out.append(r)
 print('held',name,i,len(rows),r['heldPass'],flush=True)
report={'trainQualifiedFaces':len(out),'heldQualifiedFaces':sum(r['heldPass']for r in out),'qualifiedTexels':sum(r['validTexels']for r in out if r['heldPass']),'limits':'Only second 100m vertical band below previous qualified top, eroded individual roof horizontal marks, actual semantic buildings, mutual/self-occlusion and 3-camera color agreement. Not a complete building texture or actual render.'}
(P/'named-raffles-lower-source-facades-private.json').write_text(json.dumps(dict(report=report,polys={k:v.tolist()for k,v in polys.items()},faces=out),indent=2));print(report)
