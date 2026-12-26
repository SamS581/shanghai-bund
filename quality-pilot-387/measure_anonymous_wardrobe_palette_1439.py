"""Aggregate visible clothing-region color distribution in the recorded
dusk crowd. Never extract individual crops, faces, identity, demographics,
tracks or person coordinates. Sample vertically interior portions of
anonymous semantic person-mask runs; map only plausible torso/lower-body
samples on the promenade, then aggregate into broad color classes.
Independent TRAIN-camera split, no whole appearance reserve used.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'crowd-wardrobe-1439';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'));pav=G['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rail=np.asarray(json.load(open(p/'rail-crest-current-549-private.json')));W=G['westBorder']['nodes'];wz=np.asarray([q['zM'] for q in W]);wo=np.asarray([q['smoothOffsetM'] for q in W]);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);rng=np.random.default_rng(1439)
classes=['dark neutral','medium neutral','light neutral','warm red','warm tan/olive','muted green','cool blue/cyan','muted purple'];colors=['#252833','#797b7b','#e2ded8','#b94847','#968057','#45674d','#416586','#725d83']
def gy(x,z):
 a,b,c=pav['planeYXZ'];y=a*x+b*z+c
 for q in pav['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def projected_samples(q,mask,band,rgb):
 h,w=mask.shape;ys=[];xs=[];# use interior columns at stride 3; no connected identities or tracks
 starts=np.where(mask&~np.roll(mask,1,axis=0));ends=np.where(mask&~np.roll(mask,-1,axis=0))
 # Per-column runs; no storing or tracking actual people. Dense merged
 # silhouettes and short far labels are rejected.
 by={}
 for y,x in zip(*starts):
  if x%3==0:by.setdefault(int(x),[[],[]])[0].append(int(y))
 for y,x in zip(*ends):
  if x%3==0:by.setdefault(int(x),[[],[]])[1].append(int(y))
 for x,(S,T) in by.items():
  if len(S)!=len(T):continue
  for a,b in zip(S,T):
   n=b-a+1
   if not 10<=n<=125:continue
   for fr in band:
    y=int(round(a+fr*(n-1)))
    if y<2 or y>=h-2 or x<2 or x>=w-2:continue
    if mask[y-1:y+2,x-1:x+2].mean()<.94:continue
    ys.append(y);xs.append(x)
 if len(ys)<80:return None
 ys=np.array(ys);xs=np.array(xs);lon=(xs+.5)/w*2*np.pi;lat=(.5-(ys+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1)@np.asarray(q['rotationCameraToWorld']).T;C=np.asarray(q['cameraLocalM']);bodyHeight=1.10 if band[0]<.5 else .63;t=(C[1]-gy(C[0],C[2])-bodyHeight)/np.maximum(-ray[:,1],.02)
 for i in range(4):
  P=C+ray*t[:,None];t=(C[1]-gy(P[:,0],P[:,2])-bodyHeight)/np.maximum(-ray[:,1],.02)
 P=C+ray*t[:,None];x,y,z=P.T;cx=np.interp(z,E[:,0],E[:,1]);left=cx+np.interp(z,wz,wo);right=np.interp(z,rail[:,0],rail[:,1]);ok=(ray[:,1]<-.08)&(t>3)&(t<25)&(z>E[0,0])&(z<E[-1,0])&(x>left+.35)&(x<right-.35);ys=ys[ok];xs=xs[ok];z=z[ok]
 if len(ys)<70:return None
 rh,rw=rgb.shape[:2];v=rgb[np.clip(((ys+.5)/h*rh).astype(int),0,rh-1),np.clip(((xs+.5)/w*rw).astype(int),0,rw-1)].astype('f4')/255.;return v,z
def classify(v):
 r,g,b=v.T;mx=v.max(1);mn=v.min(1);delta=mx-mn;sat=delta/np.maximum(mx,.02);lum=v@np.array([.2126,.7152,.0722]);h=np.zeros(len(v));ok=delta>1e-5;k=(mx==r)&ok;h[k]=((g[k]-b[k])/delta[k])%6;k=(mx==g)&ok;h[k]=(b[k]-r[k])/delta[k]+2;k=(mx==b)&ok;h[k]=(r[k]-g[k])/delta[k]+4;h*=60
 c=np.zeros(len(v),'i4');neutral=(sat<.24)|(delta<.075)|(lum<.17);c[neutral&(lum>=.24)&(lum<.62)]=1;c[neutral&(lum>=.62)]=2;cc=~neutral;c[cc&((h<20)|(h>=340))]=3;c[cc&(h>=20)&(h<80)]=4;c[cc&(h>=80)&(h<170)]=5;c[cc&(h>=170)&(h<260)]=6;c[cc&(h>=260)&(h<340)]=7
 # Avoid assigning deep shadow noise / saturated artificial lights a garment hue.
 return c,(lum>.035)&(lum<.91)
rows=[]
for i,q in enumerate(Q):
 id=q['id'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));rgb=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));mask=np.isin(L,[11,12]);row={'cameraRole':'geometry-reserve' if i%4==1 else 'fit','stationM':float(q['cameraLocalM'][2])}
 for name,band in [('upper',[.34,.46,.56]),('lower',[.68,.78,.86])]:
  a=projected_samples(q,mask,band,rgb)
  if a is None:continue
  v,z=a;c,m=classify(v)
  if m.sum()<70:continue
  # Only broad aggregate color distribution, not actual pixel samples.
  h=np.bincount(c[m],minlength=len(classes));row[name]={'n':int(h.sum()),'fraction':(h/h.sum()).tolist()}
 if 'upper' in row or 'lower' in row:rows.append(row)
 if i%24==0:print(i,len(rows),flush=True)
rep={'sourceCamerasAnalyzed':len(Q),'usableCameraDistributions':len(rows),'classes':classes,'displayAnalogueSwatches':colors,'regions':{},'limits':'Approximate anonymous semantic-mask interior body color aggregate, not clothing segmentation ground truth, actual material reflectance or demographic information. Source illumination, occlusion and body posture affect color. Only class fractions retained.'}
for k in ('upper','lower'):
 a=np.asarray([q[k]['fraction'] for q in rows if q['cameraRole']=='fit' and k in q]);b=np.asarray([q[k]['fraction'] for q in rows if q['cameraRole']=='geometry-reserve' and k in q]);m=np.mean(a,axis=0);n=np.mean(b,axis=0);rep['regions'][k]={'fitCameraCount':len(a),'geometryReserveCameraCount':len(b),'fitCameraBalancedFraction':m.tolist(),'geometryReserveCameraBalancedFraction':n.tolist(),'totalVariationDistance':float(abs(m-n).sum()/2),'fitTotalSamples':int(sum(q[k]['n'] for q in rows if q['cameraRole']=='fit' and k in q))}
(o/'wardrobe-1439-public.json').write_text(json.dumps(rep,indent=2));(o/'per-camera-aggregate-1439-private.json').write_text(json.dumps(rows,indent=2));print(rep,flush=True)
im=Image.new('RGB',(1040,260),'#222');d=ImageDraw.Draw(im);d.text((12,9),'Aggregate dusk crowd interior color classes, independent training-camera split (not a person image)',fill='white')
for i,(k,r) in enumerate(rep['regions'].items()):
 for j,(label,arr) in enumerate([('fit',r['fitCameraBalancedFraction']),('geometry reserve',r['geometryReserveCameraBalancedFraction'])]):
  y=40+i*70+j*28;d.text((12,y+3),k+' '+label,fill='white');x=180
  for v,col in zip(arr,colors):
   end=x+v*835;d.rectangle((int(x),y,int(end),y+22),fill=col);x=end
for i,(label,col) in enumerate(zip(classes,colors)):
 x=12+(i%4)*255;y=190+(i//4)*24;d.rectangle((x,y,x+19,y+16),fill=col);d.text((x+26,y+1),label,fill='white')
im.save(o/'wardrobe-distribution-1439-private.jpg',quality=93)
