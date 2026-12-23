"""Static photographic backdrop for a coherence ablation. Remove foreground
and detected moving objects, recover background pixels from neighboring
training cameras using proxy distances, and fill residual gaps explicitly.
This background is an appearance layer, not a volumetric reconstruction.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from PIL import Image
from prepare_mapillary_pilot import rays,project
from dense_mapillary_pilot import remap
W,H=2304,1152
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('public',type=Path);p.add_argument('ground',type=Path);p.add_argument('lamps',type=Path);p.add_argument('report',type=Path);a=p.parse_args();cv2.setNumThreads(3)
poses=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if q['role']=='train'];assert len(poses)==10
pa,pb,pc=json.load(open(a.ground/'ground.json'))['planeYXZ'];fixture=json.load(open(a.lamps))['fixtures']
C=np.array([p['cameraLocalM'] for p in poses],np.float32);R=np.array([p['rotationCameraToWorld'] for p in poses],np.float32);q=rays(W,H)
lamps=[(13.584,-22.734),*[(f['centerWorldM'][0],f['centerWorldM'][2]) for f in fixture],(12.22,-53.6)]
views=[]
for i,v in enumerate(poses):
 rgb=np.array(Image.open(a.prepared/(v['id']+'-rgb.webp')).convert('RGB'));rgb=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)
 depth=np.array(Image.open(a.public/f'view-{i}-depth.webp').convert('RGB'));dep=.4*np.exp((depth[...,0].astype(np.float32)*256+depth[...,1])*np.log(1800/.4)/65535);dep=cv2.resize(dep,(W,H),interpolation=cv2.INTER_NEAREST)
 flags=cv2.resize(depth[...,2],(W,H),interpolation=cv2.INTER_NEAREST);lab=cv2.imread(str(a.prepared/(v['id']+'-labels.png')),cv2.IMREAD_GRAYSCALE);lab=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST)
 world=q@R[i].T;sky=(world[...,1]>.45)|(lab==10)
 near=(dep<24)|(flags<120)|np.isin(lab,[4,5,6,7,11,12,13,14,15,16,17,18])
 clean=(~near)|sky
 # Mask the actual near luminaires, including missed semantic shade pixels.
 exclude=np.zeros((H,W),np.uint8)
 for x,z in lamps:
  gy=pa*x+pb*z+pc;P=np.array([[x,gy+.95,z],[x,gy+4.8,z]],np.float32);u,y=project((P-C[i])@R[i],W,H)
  dist=np.linalg.norm(C[i]-P[0]);width=int(np.clip(W*1.10/(2*np.pi*max(dist,1)),8,80))
  if abs(u[0]-u[1])<W/2:cv2.line(exclude,(int(u[0]),int(y[0])),(int(u[1]),int(y[1])),255,width+7)
 clean&=exclude==0
 clean&=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((11,11),np.uint8))==0
 views.append((rgb,dep,clean.astype(np.uint8)))
rows=[]
for i,(rgb,dep,clean) in enumerate(views):
 world=q@R[i].T;east=world[...,0]>.22;sky=world[...,1]>.30
 # Geometric proxy: distant east skyline / west architecture; approximate
 # water plane below the actual fitted promenade. These are not new depths.
 d=np.where(east,900.,np.where(dep>24,np.clip(dep,40,500),80.)).astype(np.float32)
 waterD=(-5.6-C[i,1])/np.minimum(world[...,1],-.001)
 water=east&(world[...,1]<-.025);d=np.where(water,np.clip(waterD,18,900),d);d=np.where(sky,1600,d)
 P=C[i]+world*d[...,None];valid=clean>0;out=rgb.copy();filled=np.zeros(valid.shape,bool)
 order=sorted([j for j in range(len(poses)) if j!=i],key=lambda j:np.linalg.norm(C[j]-C[i]))
 for j in order[:5]:
  other,dd,mask=views[j];u,v=project((P-C[j])@R[j],W,H);m=remap(mask,u,v,cv2.INTER_NEAREST)>0;take=m&~valid
  if take.any():color=remap(other,u,v);out[take]=color[take];filled|=take;valid|=take
 # Residual unknown background: nearest color with distance-adaptive blur.
 # Near geometry in the coherent mode hides much of this, but no surface
 # claim is made for these pixels.
 dist,idx=distance_transform_edt(~valid,return_indices=True)
 nearest=out[tuple(idx)];smooth=cv2.GaussianBlur(nearest,(0,0),10)
 unknown=~valid;out[unknown]=smooth[unknown];out[unknown&(dist<5)]=nearest[unknown&(dist<5)]
 high=np.array(Image.open(a.prepared/(poses[i]['id']+'-rgb.webp')).convert('RGB'));up=cv2.resize(out,(high.shape[1],high.shape[0]),interpolation=cv2.INTER_CUBIC);m=cv2.resize(clean.astype(np.float32),(high.shape[1],high.shape[0]),interpolation=cv2.INTER_LINEAR);m=cv2.GaussianBlur(m,(3,3),.6);sharp=np.uint8(np.clip(high*m[...,None]+up*(1-m[...,None]),0,255));Image.fromarray(sharp).save(a.public/f'view-{i}-coherent.webp',quality=89,method=4)
 rows.append({'id':poses[i]['id'],'directBackgroundPixels':int(clean.sum()),'neighborReprojectedPixels':int(filled.sum()),'explicitResidualFillPixels':int(unknown.sum())});print(rows[-1],flush=True)
a.report.write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0, modified photographic backdrop','proxyResolution':[W,H],'directSourceResolution':[3840,1920],'limits':'Far and water proxy reprojection only, no new measured geometry; unresolved pixels receive blurred nearest color. Ground, near vegetation and fixtures rendered separately. All heldout colors excluded.','views':rows},indent=2)+'\n')
