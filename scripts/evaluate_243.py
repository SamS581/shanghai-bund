import json, numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
p=Path('qa243-actual/actual');report={};W=512
poses={x['id']:x for x in json.load(open('capture/poses.json'))['poses']}
for k in ['isolated','integrated','lower']:
 q=Path('west-qa-inputs' if k=='lower' else 'east-qa-inputs');cases=json.load(open(q/('west-cases.json' if k=='lower' else 'east-cases.json')));rows=[]
 tags=['lower-off','lower-on'] if k=='lower' else ['baseline','pruned','raw']
 for c in cases:
  id=c['id'];ref=np.asarray(Image.open(q/(id+'-ref.jpg')).convert('RGB'),float)/255;mask=np.asarray(Image.open(q/(id+'-mask.png')))>128
  f=W/2/np.tan(np.deg2rad(c['fov']/2));x,y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/f,(np.arange(W,dtype=np.float32)+.5-W/2)/f);R=Rotation.from_quat(np.array(c['view']['quatWXYZ'])[[1,2,3,0]]).as_matrix();v=(np.stack([x,y,np.ones_like(x)],-1)@R)@np.array(poses[id]['rotationCameraToWorld']);n=np.linalg.norm(v,axis=-1);l=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'));u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,t,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);sky=cv2.erode(np.uint8(lab==10)*255,np.ones((7,7),np.uint8))>128
  row={'id':id,'staticPixels':int(mask.sum())}
  for tag in tags:
   fp=p/(id+'-'+tag+'-baseline.png' if k=='lower' else id+'-'+k+'-'+tag+'.png');im=np.asarray(Image.open(fp).convert('RGB'),float)/255
   if tag==tags[0]:base=im
   row[tag]=float(abs(im-ref)[mask].mean());row[tag+'Sky']=float(abs(im-ref)[sky].mean());row[tag+'ChangedPixels']=int((np.max(abs(im-base),axis=-1)>.05).sum());row[tag+'SkyChangedPixels']=int((np.max(abs(im-base),axis=-1)[sky]>.05).sum())
  rows.append(row)
 agg={tag:float(np.mean([r[tag] for r in rows])) for tag in tags};report[k]={'views':rows,'aggregate':agg};print(k,agg,[(x['id'],[(t,round(x[t],4),x[t+'ChangedPixels']) for t in tags[1:]]) for x in rows])
 r=rows[0];ids=[r['id'],min(rows,key=lambda r:r[tags[-1]]-r[tags[0]])['id'],max(rows,key=lambda r:r[tags[-1]]-r[tags[0]])['id']];ids=list(dict.fromkeys(ids));can=Image.new('RGB',((len(tags)+1)*512,len(ids)*540),'white');d=ImageDraw.Draw(can)
 for i,id in enumerate(ids):
  for j,(label,fp) in enumerate([('Held-out reference',q/(id+'-ref.jpg'))]+[(t,p/(id+'-'+t+'-baseline.png' if k=='lower' else id+'-'+k+'-'+t+'.png')) for t in tags]):
   d.text((j*512+8,i*540+8),label,fill='black');can.paste(Image.open(fp).convert('RGB'),(j*512,i*540+28))
 can.save('Bund-243-'+k+'-Comparison.jpg',quality=92)
r=json.load(open(p/'report.json'));report['offline']={'tests':len(r['results']),'errors':r['errors'],'network':r['network']};json.dump(report,open('qa243-evaluation.json','w'),indent=2)
