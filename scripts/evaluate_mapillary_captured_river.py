"""Evaluate view-sampled water appearance at entirely withheld cameras.
Compare only rays hitting a conservative corridor in the approximate river
plane, excluding dynamic objects using the heldout semantic mask. This is
appearance error, not ground truth water geometry.
"""
import json,argparse
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
from prepare_mapillary_gaussian_pilot import crop,project
p=argparse.ArgumentParser()
for n in ['prepared','split','renders','out']:p.add_argument(n,type=Path)
p.add_argument('--figure',type=Path);a=p.parse_args()
poses={q['id']:q for q in json.load(open(a.prepared/'poses.json'))['poses']};m=json.load(open(a.split));records=[];items=[]
for q in m['heldoutCameras']:
 if q['sector']!='east' or not (a.renders/(q['id']+'-old.png')).exists():continue
 pose=poses[q['photoId']];assert pose['role']=='holdout';im,mask,world,C,M,f,rays,sky=crop(pose,a.prepared,q['size'],q['directionWorld'])
 lab=np.array(Image.open(a.prepared/(pose['id']+'-labels.png')));u,v=project(rays,lab.shape[1],lab.shape[0]);labels=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 D=(-5.6-C[1])/np.minimum(world[...,1],-1e-5);P=C+world*D[...,None]
 safe=(world[...,0]>.42)&(world[...,1]<-.022)&(D>65)&(D<450)&(P[...,0]<480)&~np.isin(labels,[2,3,4,5,6,7,8,10,11,12,13,14,15,16,17,18,255])
 safe=cv2.erode(safe.astype(np.uint8),np.ones((3,3),np.uint8))>0
 comparisons={};imgs=[]
 for mode in ['old','captured']:
  out=np.array(Image.open(a.renders/(q['id']+'-'+mode+'.png')).convert('RGB'));assert out.shape==im.shape;imgs.append(out)
  err=np.mean(abs(out.astype(np.float32)-im.astype(np.float32)),axis=-1)/255
  comparisons[mode]={'MAE':float(err[safe].mean()),'medianAbsRGB':float(np.median(err[safe]))}
 records.append({'id':q['id'],'eligibleWaterPixels':int(safe.sum()),'metrics':comparisons});items.append((q,im,imgs,safe))
assert records and all(r['eligibleWaterPixels']>100 for r in records)
a.out.write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0','views':records,'limits':'Entire source photo withheld from training and rendering. Image-based appearance comparison only; water plane and lamp/rail dimensions estimated; reflection changes with time and view.'},indent=2)+'\n');print(records)
if a.figure:
 N=448;o=Image.new('RGB',(N*3,len(items)*(N+28)+20),'#111827');d=ImageDraw.Draw(o)
 for j,(q,im,imgs,safe) in enumerate(items):
  y=j*(N+28)
  for k,(x,label) in enumerate(zip([im,*imgs],['Actual withheld photograph','Previous water fallback','Photographic river sample'])):
   d.text((k*N+8,y+4),label,fill='white');o.paste(Image.fromarray(x),(k*N,y+22))
 d.text((8,o.height-17),'Observed camera viewpoints; no claim of dynamic or reconstructed water geometry.',fill='white');o.save(a.figure,quality=92)
