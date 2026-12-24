"""Prepare a streamed, geometry-preserving 1cm photographic paving patch
and frozen independent browser masks. Both scenes use identical viewer code;
only new dusk detail metadata and one actual photo-derived texture differ."""
from pathlib import Path
import json,os,shutil,cv2,numpy as np
from PIL import Image
base=Path('combined-browser-347/candidate');out=Path('paving-browser-349');qa=Path('paving-qa-349');qa.mkdir(exist_ok=True)
r=json.load(open('near-paving-345/report.json'));m=json.load(open(base/'Full-scene/scene-manifest.json'));spec=next(x for x in m['coherentPavement']['tiles'] if x['tile']=='tile-10');g=m['pavement'];a,b,c=g['planeBands'][-1]['planeYXZ'];old=np.array(Image.open(base/'Full-scene'/spec['file']).convert('RGBA'));new=np.array(Image.open('near-paving-345/paving-1cm-consensus.png').convert('RGBA'));V=json.load(open('near-rail-held-336/views.json'));ps={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};S=320
for i,q in enumerate(V):
 W,H=q['size'];f=q['intrinsics'][0];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);Y,X=np.mgrid[0:H,0:W].astype('f4');d=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones_like(X)],-1)@R;t=(a*C[0]+b*C[2]+c-C[1])/(d[...,1]-a*d[...,0]-b*d[...,2]+1.e-12);P=C+t[...,None]*d
 def sample(im,bounds,tex):
  x0,z0,*_=bounds;u=((P[...,0]-x0)/tex-.5).astype('f4');v=((P[...,2]-z0)/tex-.5).astype('f4');return cv2.remap(im[...,3],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 role=ps[q['photoId']];assert role['role']=='holdout'
 lab=np.asarray(Image.open(Path('capture/holdout')/(q['photoId']+'-labels.png')));rays=d@np.array(role['rotationCameraToWorld']);nn=np.linalg.norm(rays,axis=-1);lu=((np.arctan2(rays[...,0],-rays[...,2])%(2*np.pi))*lab.shape[1]/(2*np.pi)-.5).astype('f4');lv=((.5-np.arcsin(rays[...,1]/nn)/np.pi)*lab.shape[0]-.5).astype('f4');L=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1')),lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 x0,z0,x1,z1=r['boundsXZ'];margin=np.minimum.reduce([P[...,0]-x0,P[...,2]-z0,x1-P[...,0],z1-P[...,2]])
 mask=(t>0)&(t<13)&np.isin(L,[0,1])&(dy==0)&(sample(old,spec['boundsXZ'],spec['texelM'])>253)&(sample(new,r['boundsXZ'],r['texelM'])>253)&(margin>.25)
 mask=cv2.erode(np.uint8(mask)*255,np.ones((5,5),'u1'));off=(W-H)//2;mask=cv2.resize(mask[:,off:off+H],(S,S),interpolation=cv2.INTER_NEAREST);mask=cv2.erode(mask,np.ones((3,3),'u1'))
 name=f'rail-held-{i}';Image.fromarray(mask).save(qa/(name+'-mask.png'));shutil.copy(Path('rail-browser-qa-338')/(name+'-ref.png'),qa/(name+'-ref.png'));print(name,int((mask>0).sum()))
shutil.copy('rail-browser-qa-338/cases.json',qa/'cases.json')
for n in ('baseline','candidate'):
 a=out/n;fs=a/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
 shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',a/'Bund-quality-viewer.html')
 if n=='candidate':
  doc=json.load(open(fs/'scene-manifest.json'));doc['version']='0.349-candidate';doc['nativePavingDetail']={'tile':'tile-10','file':'paving-1cm-consensus.png','boundsXZ':r['boundsXZ'],'dimensions':r['dimensions'],'texelM':r['texelM'],'observedAreaM2':r['observedAreaM2'],'source':'14 actual training panoramas; 2+ corroborated, no holdouts; dusk only'}
  (fs/'scene-manifest.json').unlink();(fs/'scene-manifest.json').write_text(json.dumps(doc,separators=(',',':')));shutil.copy('near-paving-345/paving-1cm-consensus.png',fs/'paving-1cm-consensus.png')
 print(n,len(list(fs.iterdir())))
