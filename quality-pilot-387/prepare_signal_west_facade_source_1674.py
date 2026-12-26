"""Native rectilinear calibrated west-facing capture with conservative
existing Cityscapes semantic building mask. Only static architectural
surface class is eligible for projective texture; people, foliage, road,
sky, vehicles and uncertain labels excluded."""
from pathlib import Path
import numpy as np,json,sys
from scipy.ndimage import map_coordinates,binary_closing,binary_erosion,distance_transform_edt
from PIL import Image
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-west-native-facade-1674';O.mkdir(exist_ok=True)
d=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz'); C=d['C'];R=d['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
files={f.stem:f for folder in ('original-panoramas-1497','original-panoramas-1504')for f in(J/folder).glob('*.jpg')}
W,H,F=1800,1200,1200;delta=np.array([-25.,-2.,5.]);f=delta/np.linalg.norm(delta);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5));rays=f+xx[:,:,None]/F*r+yy[:,:,None]/F*u;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
rows=[]
for i in ([int(x) for x in sys.argv[1:]] if len(sys.argv)>1 else (65,62,60,73,70)):
 loc=rays@R[i];im=np.asarray(Image.open(files[cam[i]['id']]).convert('RGB'));hh,ww=im.shape[:2];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(loc[...,1]);mx=th/(2*np.pi)*ww-.5;my=np.clip((.5-el/np.pi)*hh-.5,0,hh-1)
 src=np.stack([map_coordinates(im[:,:,j],(my,mx),order=1,mode='wrap')for j in range(3)],axis=-1).astype(np.uint8)
 labels=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));lh,lw=labels.shape
 crop=map_coordinates(labels,((.5-el/np.pi)*lh-.5,th/(2*np.pi)*lw-.5),order=0,mode='wrap')
 mask=(crop==2)|(crop==3);mask=binary_closing(mask,structure=np.ones((3,3)));dist=distance_transform_edt(mask);alpha=np.clip((dist-4)/5,0,1)
 rgba=np.dstack([src,np.uint8(alpha*255+.5)]);Image.fromarray(rgba).save(O/f'source{i}-west-architecture-alpha-private.png')
 Image.fromarray(src).resize((900,600),Image.Resampling.LANCZOS).save(O/f'source{i}-west-photo-private.jpg',quality=94)
 proof=src.copy();proof[alpha<.5]=np.uint8(proof[alpha<.5]*.26);Image.fromarray(proof).resize((900,600)).save(O/f'source{i}-west-mask-private.jpg',quality=93)
 rows.append({'camera':i,'architectureMaskPixels':int((alpha>.5).sum()),'photoPixels':W*H});print(rows[-1])
def b(x):return np.array([x[0],-x[2],x[1]])
prior=O/'west-source-mask-public.json'
if prior.exists():
 old=json.load(open(prior)).get('rows',[]);new={r['camera']:r for r in old+rows};rows=list(new.values())
rep={'fitCameraCandidates':[60,65,73],'candidateReserveCamera':62,'cameraDirectionXYZ':delta.tolist(),'cameraBasisBlender':np.stack([b(r),b(u),b(f)],axis=1).tolist(),'cropWidth':W,'cropHeight':H,'focalPixels':F,'rows':rows,'limits':'Conservative resampled 1024x512 panorama semantic architecture class, imperfect boundaries. No dynamic classes or low-confidence labels retained. Native original photo not published.'};(O/'west-source-mask-public.json').write_text(json.dumps(rep,indent=2))
