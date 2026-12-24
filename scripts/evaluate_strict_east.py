"""Compare strict-east actual GPU results to previous two exact WebGL variants
and frozen held-out reference. Also measure sky pixels excluded from static scoring."""
import numpy as np,json,cv2,argparse
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
a=argparse.ArgumentParser();a.add_argument('actual',type=Path);args=a.parse_args()
p=args.actual;before=Path('integrated234-actual');q=Path('east-qa-inputs');poses={x['id']:x for x in json.load(open('capture/poses.json'))['poses']}
rows=[];W=512
for c in json.load(open(q/'east-cases.json')):
 id=c['id'];target=np.asarray(Image.open(q/(id+'-ref.jpg')).convert('RGB'),float)/255;mask=np.asarray(Image.open(q/(id+'-mask.png')))>128;row={'id':id,'staticPixels':int(mask.sum())}
 f=W/2/np.tan(np.deg2rad(c['fov']/2));x,y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/f,(np.arange(W,dtype=np.float32)+.5-W/2)/f);R=Rotation.from_quat(np.array(c['view']['quatWXYZ'])[[1,2,3,0]]).as_matrix();v=(np.stack([x,y,np.ones_like(x)],-1)@R)@np.array(poses[id]['rotationCameraToWorld']);n=np.linalg.norm(v,axis=-1);l=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'));u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,t,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);sky=cv2.erode(np.uint8(lab==10)*255,np.ones((7,7),np.uint8))>128
 frames=[before/(id+'-east-before.png'),before/(id+'-east-after.png'),p/(id+'-east-strict.png')];base=np.asarray(Image.open(frames[0]).convert('RGB'),float)/255
 for mode,fp in zip(['baseline','v3','strict'],frames):
  im=np.asarray(Image.open(fp).convert('RGB'),float)/255;row[mode]=float(np.abs(im-target)[mask].mean());row[mode+'Sky']=float(np.abs(im-target)[sky].mean());row[mode+'SkyChangedPixels']=int((np.max(abs(im-base),axis=-1)[sky]>.05).sum())
 rows.append(row);print(row)
avg={k:float(np.mean([r[k] for r in rows])) for k in ['baseline','v3','strict','baselineSky','v3Sky','strictSky']}
print(avg);json.dump({'views':rows,'aggregate':avg},open('strict236-east-eval.json','w'),indent=2)
# Worst previous sky contamination plus two best improvement examples, no cherry-picked-only report.
ids=[max(rows,key=lambda r:r['v3SkyChangedPixels'])['id']]+[x['id'] for x in sorted(rows,key=lambda r:r['baseline']-r['strict'],reverse=True) if x['id']!=max(rows,key=lambda r:r['v3SkyChangedPixels'])['id']][:2]
canvas=Image.new('RGB',(W*4,(W+28)*len(ids)),(245,245,245));d=ImageDraw.Draw(canvas)
for i,id in enumerate(ids):
 for j,(lab,fp) in enumerate([('Reference',q/(id+'-ref.jpg')),('Original Gaussian',before/(id+'-east-before.png')),('Broad photo mask',before/(id+'-east-after.png')),('Strict photo mask',p/(id+'-east-strict.png'))]):
  d.text((j*W+8,i*(W+28)+8),lab,fill='black');canvas.paste(Image.open(fp).convert('RGB').resize((W,W)),(j*W,i*(W+28)+28))
canvas.save('Bund-Strict-East-236-Actual-Comparison.jpg',quality=90)
