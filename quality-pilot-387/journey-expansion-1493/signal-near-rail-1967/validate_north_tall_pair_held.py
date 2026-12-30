"""Independent held validation of the four train-qualified tall tower roof corners.
Short building source trial remains rejected. No fitting or thresholds modified.
"""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,label,map_coordinates
from scipy.spatial.transform import Rotation
P0=json.load(open('CP1370-north-three-tower-roof-fit-training-private.json'));assert not P0['allTrainPass'] and all(P0['fits'][n]['passTrain']for n in ['left-0','left-1','right-0','right-1'])
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=json.load(open('magnolia-face11-prior-q79-actual-audit-private.json'))['camera'];ROT=Rotation.from_euler('xyz',C['rotation']);W,H=800,640;F=W*C['lens']/36
# Held search windows frozen from training window trend only. No use of fitted
# projected positions to define the independent detector's window.
REG={
53:[(657,704,295,330),(704,754,298,337)],
61:[(660,712,294,328),(711,760,298,333)],
72:[(671,720,292,328),(720,768,298,335)],
85:[(681,732,292,327),(731,782,298,332)],
92:[(689,739,291,328),(739,788,298,332)],
99:[(696,747,291,328),(746,797,298,333)],
107:[(704,757,290,328),(754,799,298,333)],
114:[(711,764,290,328),(762,799,298,333)]}
assert list(REG)==P0['rule']['heldRows'] and all(P[i]['role']=='holdout' for i in REG)
def detect(im,r):
 x0,x1,y0,y1=r;block=im[y0:y1,x0:x1];sky=np.median(im[max(0,y0-14):y0-3,x0:x1].reshape(-1,3),axis=0);m=np.mean(sky-block,axis=-1)>.065;m=binary_closing(m,iterations=1);lab,n=label(m)
 if n<1:return None
 counts=np.bincount(lab.ravel());counts[0]=0;ident=np.argmax(counts);yy,xx=np.where(lab==ident)
 if len(xx)<70:return None
 top=float(np.quantile(yy,.06));band=yy<=top+9
 if band.sum()<20:return None
 left=float(np.quantile(xx[band],.04));right=float(np.quantile(xx[band],.96))
 if right-left<16 or left<=2 or right>=x1-x0-3:return None # no clipped edge marks
 lband=(xx>=left)&(xx<=left+(right-left)*.25);rband=(xx>=right-(right-left)*.25)&(xx<=right)
 return [[x0+left,y0+float(np.quantile(yy[lband],.03))],[x0+right,y0+float(np.quantile(yy[rband],.03))]]
def project(p,i):
 a=ROT.inv().apply(np.asarray(p)-B@np.asarray(P[i]['cameraLocalM']));return np.array([W/2-.5+F*a[0]/-a[2],H/2-.5-F*a[1]/-a[2]])
xx,yy=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);d=np.stack([(xx-W/2)/F,(H/2-yy)/F,-np.ones_like(xx)],-1);d=ROT.apply(d.reshape(-1,3));d/=np.linalg.norm(d,axis=-1)[:,None]
records=[];errs={k:[] for k in ['left-0','left-1','right-0','right-1']};contact=Image.new('RGB',(4*400,2*340));draw=ImageDraw.Draw(contact)
for k,(i,regions) in enumerate(REG.items()):
 q=P[i];a=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{q['id']}-rgb.webp"))).convert('RGB'));c=d@B@np.asarray(q['rotationCameraToWorld']);lon=np.arctan2(-c[:,0],c[:,2]);lat=np.arcsin(np.clip(c[:,1],-1,1));hh,ww=a.shape[:2];uv=[(.5-lat/np.pi)*hh-.5,(lon/(2*np.pi)+.5)*ww-.5];p=np.stack([map_coordinates(a[:,:,j],uv,order=1,mode='wrap')for j in range(3)],-1).reshape(H,W,3);im=Image.fromarray(p.astype('uint8'));S={};paint=ImageDraw.Draw(im)
 for n,r in zip(['left','right'],regions):
  marks=detect(p.astype(np.float32)/255,r)
  if not marks:S[n]=dict(visible=False);continue
  row=[]
  for j,v in enumerate(marks):
   name=f'{n}-{j}';pred=project(P0['fits'][name]['pointWorld'],i);e=float(np.linalg.norm(pred-v));errs[name].append(e);row.append(dict(mark=v,projection=pred.tolist(),errorPx=e));x,y=v;paint.ellipse((x-3,y-3,x+3,y+3),outline='lime');x,y=pred;paint.ellipse((x-3,y-3,x+3,y+3),outline='red')
  S[n]=dict(visible=True,corners=row)
 records.append(dict(row=i,towers=S));x=k%4*400;y=k//4*340;contact.paste(im.resize((400,320)),(x,y+20));draw.text((x+5,y+2),f'{i} HELD green observed / red fitted',fill='white')
contact.save('CP1370-north-tall-pair-held-roof-proof-private.jpg',quality=95)
Q=P0['rule'];results={n:dict(visibleHeldViews=len(e),medianPx=float(np.median(e))if e else None,p90Px=float(np.quantile(e,.9))if e else None,passHeld=bool(len(e)>=Q['minimumHeldVisibleViews'] and np.median(e)<=Q['maxHeldMedianPx'] and np.quantile(e,.9)<=Q['maxHeldP90Px']))for n,e in errs.items()}
out=dict(trainRuleUnchanged=True,shortRejected=True,records=records,results=results,passTallPairHeld=all(q['passHeld']for q in results.values()),limits='Held sky-edge detector marked only unclipped roof corners. No full footprint, ground datum, true height, depth thickness or material claim.')
Path('CP1370-north-tall-pair-roof-fit-held-private.json').write_text(json.dumps(out,indent=2));print(results);print('PASS',out['passTallPairHeld'])
