"""Evaluate a withheld middle photograph at the same virtual perspective.
The target camera pose was used in calibration and the static stereo
pipeline, so this is a held-out *appearance* test, not independent depth
or pose validation. Dynamic people, cars and water invalidate full-image
photometric completeness as a realism measure."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('renders',type=Path);p.add_argument('report',type=Path);p.add_argument('--comparison',type=Path);a=p.parse_args()
pose=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses'][1];R=np.array(pose['rotationCameraToWorld']);im=np.array(Image.open(a.frames/(pose['id']+'.jpg')).convert('RGB'))
poses=json.load(open(a.renders/'corridor-camera-poses.json'));out=[]
fig=Image.new('RGB',(1200,940),'#202329');draw=ImageDraw.Draw(fig)
for i,name in enumerate(('bund','pudong','north')):
 info=next(r for r in poses if r['name']=='heldout-'+name);render=np.array(Image.open(a.renders/f'corridor-heldout-{name}.png').convert('RGB'))
 h,w=render.shape[:2];x,y=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);f=h/2/np.tan(np.radians(68/2))
 dirs=np.stack([(x-w/2)/f,-(y-h/2)/f,-np.ones_like(x)],-1);dirs/=np.linalg.norm(dirs,axis=-1,keepdims=True)
 world=dirs@np.array(info['matrix']).reshape(4,4,order='F')[:3,:3].T;local=world@R
 u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))*2048/(2*np.pi)-.5;v=np.arccos(np.clip(local[...,1],-1,1))*1024/np.pi-.5
 ref=cv2.remap(im,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 # Static central band excludes bottom dynamic foreground, sky and labels.
 # This is a fixed screen-space ROI not a perfect semantic segmentation.
 if name=='bund':mask=(v>360)&(v<498)&(u>1190)&(u<1910)
 elif name=='pudong':mask=(v>335)&(v<500)&(u>270)&(u<790)
 else:mask=(v>390)&(v<495)
 mask&=(y<h-25)&(y>15)
 e=(render.astype(np.float32)-ref.astype(np.float32))/255
 mae=float(np.mean(abs(e[mask])));mse=float(np.mean(e[mask]**2));psnr=float(-10*np.log10(max(mse,1e-12)))
 out.append({'look':name,'staticBandPixels':int(mask.sum()),'MAE_0to1':mae,'PSNR_dB':psnr,'fullMAE_0to1':float(np.mean(abs(e)))})
 for j,img in enumerate((ref,render)):
  q=Image.fromarray(img);q.thumbnail((590,285));fig.paste(q,(j*600,i*310+24))
 draw.text((8,i*310+5),'Withheld source photo · '+name,fill='white');draw.text((608,i*310+5),f'Novel view from other two photos · band MAE {mae:.3f}',fill='white')
result={'source':'andreymaznyak / Mapillary CC BY-SA 4.0','method':'Source 1 excluded from render, exact same calibrated perspective. Static selected image bands are approximate and include some non-static pixels. Source 1 participated in camera and stereo depth calibration. Appearance holdout only, not held-out geometry.','views':out}
a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if a.comparison:fig.save(a.comparison,quality=90)
