"""Whole-photo independent kiosk-region before and after; separate geometry-
reserve source appearance comparison. Region derives from prefit physical
booth extent, not measured after rendering; training geometry reserve69
is not wholly withheld elsewhere in scene."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-kiosk-fit-private.json'));P=np.asarray(D['points']);B=np.asarray(D['rearLeft']);D0=P[1]-P[0];D0[2]=0;D0/=np.linalg.norm(D0);D1=B[0]-P[0];D1[2]=0;D1-=D0*(D0@D1);D1/=np.linalg.norm(D1)
base=P[2].copy();base[2]=np.mean(P[2:,2]);a=json.load(open(R/'original-corridor-third-west-kiosk-audit-private.json'))['kiosk'];h=a['groundToRoofM'];bounds=np.array([base+D0*x+D1*y+np.array([0,0,z])for x in (-.11,D['widthM']+.11)for y in (-.11,D['depthM']+.11)for z in (D['whiteBodyHeightM']+.135-h,D['whiteBodyHeightM']+.135)]);C={q['row']:q for name in ('original-corridor-third-west-reserve-reference-cameras-private.json','original-corridor-third-west-kiosk-cameras-private.json')for q in json.load(open(R/name))};report=[];sheet=Image.new('RGB',(1350,540),'#222');draw=ImageDraw.Draw(sheet)
for n,i in enumerate([61,69]):
 q=C[i];Q=bounds[:,[0,2,1]]*[1,1,-1];p=(Q-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;uv=np.asarray(q['principal'])+q['focalPx']*p[:,:2]/p[:,2,None];lo=np.maximum(0,np.floor(uv.min(0)-4).astype(int));hi=np.minimum(q['resolution'],np.ceil(uv.max(0)+4).astype(int));part='holdout' if i==61 else 'train';src=Image.open(R/f'original-corridor-third-west-{i}-{part}-source-private.jpg').convert('RGB');new=Image.open(R/f'original-corridor-third-west-kiosk-{i}-actual-private.png').convert('RGB');rect=(lo[0],lo[1],hi[0],hi[1]);m=np.asarray(src.crop(rect),float)/255;z=np.asarray(new.crop(rect),float)/255;rec=dict(row=i,part='whole-photo holdout' if i==61 else 'kiosk landmark reserved; scene training photo',pixels=m.shape[0]*m.shape[1],afterError=float(np.mean(abs(m-z))))
 ims=[('Source',src),('New kiosk + trunks',new)]
 if i==61:
  old=Image.open(R/'original-corridor-third-west-textured-61-actual-private.png').convert('RGB');a0=np.asarray(old.crop(rect),float)/255;rec['priorError']=float(np.mean(abs(m-a0)));rec['reduction']=1-rec['afterError']/rec['priorError'];ims=[('Source',src),('Prior missing kiosk',old),('Actual reconstructed',new)]
 report.append(rec)
 for k,(name,im) in enumerate(ims):
  crop=im.crop(rect);crop.thumbnail((420,224));sheet.paste(crop.resize((int(crop.width*min(420/crop.width,224/crop.height)),int(crop.height*min(420/crop.width,224/crop.height)))),(k*450,n*270+28));draw.text((k*450+4,n*270+7),f'{i} {name}',fill='white')
sheet.save(R/'original-corridor-third-kiosk-actual-comparison-private.jpg',quality=94);(R/'original-corridor-third-kiosk-actual-metrics-private.json').write_text(json.dumps(report,indent=2));print(report)
