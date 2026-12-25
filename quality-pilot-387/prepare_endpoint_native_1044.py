"""High-focal calibrated endpoint source crops from the original verified
7680x3840 panoramas, separate whole-photo reserve views. No appearance
generation. Aim toward real mapped visual-only continuation."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path(__file__).resolve().parent;d=p/'endpoint-native-1044';d.mkdir(exist_ok=True);V=json.load(open('capture/poses.json'))['poses'];M=json.load(open(p/'endpoint-map-1039/endpoint-map-1039-public.json'));W,H=1400,850;F=1500.;yy,xx=np.mgrid[:H,:W].astype('f4');rays=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1);rows=[]
for direction,desired,hold,zt in [('south',[245,255,265,275,285,294],[249,269,289],340),('north',[-200,-190,-180,-170,-160,-150],[-195,-175,-155],-250)]:
 st=sorted([q for q in M['visualOnlyStations'] if q['direction']==direction],key=lambda q:q['stationM']);T=np.array([np.interp(zt,[q['stationM'] for q in st],[q['mappedPedestrianX'] for q in st]),.2,zt])
 for role,zz in [('train',desired),('holdout',hold)]:
  used=set();grid=Image.new('RGB',(700*2,450*((len(zz)+1)//2)),'#222');label=ImageDraw.Draw(grid)
  for i,z in enumerate(zz):
   q=min([q for q in V if q['role']==role],key=lambda q:abs(q['cameraLocalM'][2]-z));sid=q['id']
   if sid in used:continue
   used.add(sid);C=np.array(q['cameraLocalM']);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);ray=rays@R@np.asarray(q['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
   im=np.array(Image.open(Path('native-route-'+role)/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2];a=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);name=f'{direction}-{role}-{C[2]:.2f}';I=Image.fromarray(a);I.save(d/(name+'-private.jpg'),quality=96)
   # Training labels for scene class gates only, holdout never used for fitting.
   if role=='train':
    L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));Y,X=L.shape;L=cv2.remap(L,(u*X-.5).astype('f4'),(v*Y-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);Image.fromarray(L).save(d/(name+'-labels-private.png'))
   xy=(i%2*700,i//2*450);I=I.resize((700,425));grid.paste(I,xy);label.text((xy[0]+5,xy[1]+428),name,fill='white');rows.append({'name':name,'heading':direction,'role':role,'sourceId':sid,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W]})
  grid.save(d/(direction+'-'+role+'-grid-private.jpg'),quality=93)
(d/'views-1044-private.json').write_text(json.dumps(rows,indent=2));print([(q['name'],q['role']) for q in rows],flush=True)
