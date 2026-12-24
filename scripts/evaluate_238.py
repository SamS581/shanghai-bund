import numpy as np,cv2,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
p=Path('qa238-actual');poses={v['id']:v for v in json.load(open('capture/poses.json'))['poses']};W=512
def image(f):return np.asarray(Image.open(f).convert('RGB').resize((W,W),Image.Resampling.LANCZOS),float)/255
def evaluate(mask,ref,b,a):
 return {'pixels':int(mask.sum()),'before':float(np.abs(b-ref)[mask].mean()),'after':float(np.abs(a-ref)[mask].mean())} if mask.any() else None
near=[];water=[]
for i,c in enumerate(json.load(open('near08-09-qa-cases.json'))):
 tile=c['tile'][-2:];v=c['view'];f=Path('direct-near-'+tile)/'holdout/images'/v['name']
 rgba=np.asarray(Image.open(f).convert('RGBA').resize((W,W),Image.Resampling.LANCZOS));ref=rgba[:,:,:3]/255;mask=cv2.erode(np.uint8(rgba[:,:,3]>240),np.ones((3,3),np.uint8))>0
 b=image(p/f'before-near-{i}.png');a=image(p/f'after-near-{i}.png');near.append({'case':i,'id':c['id'],'tile':tile,'heading':c['heading'],**evaluate(mask,ref,b,a)})
for i,c in enumerate(json.load(open('east-qa-inputs/east-cases.json'))):
 id=c['id'];v=c['view'];f=W/2/np.tan(np.deg2rad(c['fov']/2));x,y=np.meshgrid((np.arange(W,dtype=float)+.5-W/2)/f,(np.arange(W,dtype=float)+.5-W/2)/f);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();world=np.stack([x,y,np.ones_like(x)],-1)@R;world/=np.linalg.norm(world,axis=-1)[...,None];ray=world@np.array(poses[id]['rotationCameraToWorld']);d=(v['cameraWorldM'][1]+5.6)/np.maximum(-world[...,1],.0001);l=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'));u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,t,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 mask=(lab==0)&(world[...,0]>.45)&(world[...,1]<-.012)&(d>40)&(d<400);mask=cv2.erode(np.uint8(mask),np.ones((5,5),np.uint8))>0
 ref=image(Path('east-qa-inputs')/(id+'-ref.jpg'));b=image(p/f'before-east-{i}.png');a=image(p/f'after-east-{i}.png');r=evaluate(mask,ref,b,a)
 if r:water.append({'case':i,'id':id,**r});Image.fromarray(np.uint8(mask)*255).save(p/f'water-mask-{i}.png')
def summary(rs):return {k:float(np.mean([r[k] for r in rs])) for k in ('before','after')}
report={'near':near,'water':water,'aggregate':{'near08':summary([r for r in near if r['tile']=='08']),'near09':summary([r for r in near if r['tile']=='09']),'water':summary(water)},'limits':'Exact static alpha masks for near tile crops. Water ROI uses frozen heldout unknown/water label and eastward downward ray distance 40–400m, eroded; this is estimated eligibility, not wave-motion truth. Actual GPU output before/after; no holdout used for training.'}
print(json.dumps(report,indent=2));json.dump(report,open('qa238-evaluation.json','w'),indent=2)
s=Image.new('RGB',(1536,540*3),(244,244,244));d=ImageDraw.Draw(s)
for j,i in enumerate([0,4]):
 c=json.load(open('near08-09-qa-cases.json'))[i];f=Path('direct-near-'+c['tile'][-2:])/'holdout/images'/c['view']['name']
 for k,(lab,img) in enumerate([('Held-out source',Image.open(f).convert('RGB')),('Before',Image.open(p/f'before-near-{i}.png')),('After',Image.open(p/f'after-near-{i}.png'))]):
  d.text((k*512+8,j*540+8),lab,fill='black');s.paste(img.resize((512,512)),(k*512,j*540+28))
i=6;c=json.load(open('east-qa-inputs/east-cases.json'))[i]
for k,(lab,fp) in enumerate([('Held-out source',Path('east-qa-inputs')/(c['id']+'-ref.jpg')),('Before',p/f'before-east-{i}.png'),('After',p/f'after-east-{i}.png')]): 
 d.text((k*512+8,1088),lab,fill='black');s.paste(Image.open(fp).convert('RGB').resize((512,512)),(k*512,1108))
s.save('Bund-238-Actual-Comparison.jpg',quality=93)
