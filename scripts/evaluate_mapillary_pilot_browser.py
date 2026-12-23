"""Compare identical browser views against complete held-out panoramas.
The source camera poses are shared provider priors. Low eye/lateral probes
cannot be evaluated as ground truth from these high camera positions.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from prepare_mapillary_pilot import project
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('browser_report',type=Path);p.add_argument('report',type=Path);p.add_argument('--figure',type=Path);a=p.parse_args()
poses={q['id']:q for q in json.load(open(a.prepared/'poses.json'))['poses']};browser=json.load(open(a.browser_report));groups={}
for r in browser['records']:groups.setdefault((r['id'],tuple(r['direction'])),{})[r['variant']]=r
rows=[];pics={}
for (id,dir),group in groups.items():
 p0=poses[id];assert p0['role']=='holdout';r=next(iter(group.values()));w,h=r['width'],r['height'];d=np.array(dir,np.float32);d/=np.linalg.norm(d);right=np.cross(d,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,d)
 f=h/2/np.tan(np.deg2rad(r['fovDeg']/2));x,y=np.meshgrid((np.arange(w)+.5-w/2)/f,-(np.arange(h)+.5-h/2)/f)
 world=d+x[...,None]*right+y[...,None]*up;world/=np.linalg.norm(world,axis=-1,keepdims=True);q=world@np.array(p0['rotationCameraToWorld'])
 im=np.array(Image.open(a.prepared/(id+'-rgb.webp')).convert('RGB'));u,v=project(q,im.shape[1],im.shape[0]);ref=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 lab=cv2.imread(str(a.prepared/(id+'-labels.png')),cv2.IMREAD_GRAYSCALE);u,v=project(q,lab.shape[1],lab.shape[0]);labels=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 valid=~np.isin(labels,[10,11,12,13,14,15,16,17,18,255]);valid[-32:]=False
 # Exclude moving-object mask boundaries and sky. Ground requires downward
 # rays to distinguish mislabeled water and sky; architecture separately.
 nonmoving=cv2.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8))>0
 ground=nonmoving&np.isin(labels,[0,1,9])&(world[...,1]<-.18)
 arch=nonmoving&np.isin(labels,[2,3,4,5,6,7])&(world[...,1]>-.28)
 veg=nonmoving&(labels==8);mask=ground|arch|veg
 stats={}
 for name,r0 in group.items():
  if name=='diagnostic':continue
  actual=np.array(Image.open(r0['file']).convert('RGB'));assert actual.shape==ref.shape
  err=np.abs(actual.astype(np.float32)-ref.astype(np.float32)).mean(-1)/255
  m={}
  for key,region in [('static',mask),('ground',ground),('architecture',arch),('vegetation',veg)]:
   if region.sum()>100:m[key]={'pixels':int(region.sum()),'medianAbsRGB':float(np.median(err[region])),'meanAbsRGB':float(np.mean(err[region]))}
  stats[name]=m
  pics[(id,tuple(dir),name)]=actual
 pics[(id,tuple(dir),'reference')]=ref
 rows.append({'id':id,'direction':list(dir),'variants':stats})
report={'source':'Actual withheld 2026 Mapillary panorama perspective crops, no held-out image part of candidate','limits':'Static region masks are approximate; pose prior shared; scores avoid sky and moving people, but segmentation mistakes/occlusions remain. Creature/plant shadows, lighting and unseen geometry can reduce image similarity. Eye-height/lateral probes are visual stress tests only.','views':rows}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if a.figure:
 mid='1875548183573593';select=[(id,d) for id,d in groups if id==mid]
 variants=['reference','raw','coherent']
 if not all((mid,select[0][1],x) in pics for x in variants):variants=['reference','hybrid','diagnostic']
 out=Image.new('RGB',(1500,365*len(select)+84),'#101724');dr=ImageDraw.Draw(out);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';title=ImageFont.truetype(font,25);small=ImageFont.truetype(font,17)
 dr.text((18,9),'Identical, completely withheld camera position: reference vs actual WebGL renders',font=title,fill='white')
 for i,(id,d) in enumerate(select):
  for j,name in enumerate(variants):
   if (id,d,name) not in pics:continue
   im=Image.fromarray(pics[id,d,name]).resize((488,305));x=10+j*500;y=46+i*365;out.paste(im,(x,y));dr.text((x+5,y+309),f'{name} · direction {d}',font=small,fill='white')
 dr.text((12,out.height-24),'Source: andreymaznyak / Mapillary, CC BY-SA 4.0. Same frozen provider camera prior. No held-out image contributed to render.',font=small,fill='#c4d4e8');out.save(a.figure,quality=92)
