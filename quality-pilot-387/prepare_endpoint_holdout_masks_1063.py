"""Frozen two fully withheld native endpoint photos. Source-only fixed
pavement polygon, eroded static semantic labels, captured grade ray
intersection outside original route. Masks for evaluation only."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path(__file__).resolve().parent;d=p/'endpoint-native-1044';out=p/'endpoint-surface-1052'
V={q['name']:q for q in json.load(open(d/'views-1044-private.json'))};poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'};E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
Pav=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 zz=np.clip(z,E[0,0],E[-1,0]);a,b,c=Pav['planeYXZ'];y=a*x+b*zz+c
 for q in Pav['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((zz-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*zz+c)*t
 return y
# Manually delineated broad visible actual pavement area, not candidate
# mask. Conservative edge margin excludes water and planted border.
polys={'north-holdout--195.41':[(100,850),(180,690),(320,550),(430,450),(540,410),(710,420),(900,500),(1060,630),(1160,850)],
'south-holdout-281.92':[(30,850),(165,675),(330,520),(435,440),(530,410),(740,420),(995,510),(1230,650),(1399,850)]}
rows=[];proof=Image.new('RGB',(1400,850),'#222')
for i,(k,poly) in enumerate(polys.items()):
 q=V[k];assert q['role']=='holdout';pose=poses[q['sourceId']];W,H=1400,850;yy,xx=np.mgrid[:H,:W];R=np.asarray(q['R']);ray=np.stack(((xx+.5-W/2)/q['F'],(yy+.5-H/2)/q['F'],np.ones_like(xx)),axis=-1)@R;C=np.array(q['C'])
 a=ray@np.asarray(pose['rotationCameraToWorld']);a/=np.linalg.norm(a,axis=-1,keepdims=True);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/holdout')/(q['sourceId']+'-labels.png')));lh,lw=L.shape;lab=cv2.remap(L,(u*lw-.5).astype('f4'),(v*lh-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 land=cv2.erode(np.isin(lab,[0,1]).astype('u1'),np.ones((7,7),'u1'))>0
 static=~np.isin(lab,[11,12,13,14,15,16,17,18]);static=cv2.erode(static.astype('u1'),np.ones((5,5),'u1'))>0
 ny=ray[...,1];T=np.where(ny<-.015,(gy(C[0],C[2])-C[1])/np.minimum(ny,-.015),0.)
 for _ in range(4):
  X=C[0]+T*ray[...,0];Z=C[2]+T*ray[...,2];T=np.where(ny<-.015,(gy(X,Z)-C[1])/np.minimum(ny,-.015),0.)
 Z=C[2]+T*ray[...,2];outside=(Z<E[0,0]-.35) if k.startswith('north') else (Z>E[-1,0]+.35)
 mask=Image.new('L',(W,H));ImageDraw.Draw(mask).polygon(poly,fill=255);polyMask=np.asarray(mask)>0
 ext=polyMask&outside&(T>3)&(T<90);ground=ext&land
 roiStatic=polyMask&static # independent broad lower scene (not just ground)
 for name,m in [('ground',ground),('static',roiStatic),('person',polyMask&np.isin(lab,[11,12])),('area',polyMask)]:
  Image.fromarray(np.uint8(m)*255).save(out/(k+'-'+name+'-1063.png'))
 im=np.asarray(Image.open(d/(k+'-private.jpg')).convert('RGB')).copy();im[ground]=(im[ground]*.35+np.array([35,255,80])*.65).astype('u1');I=Image.fromarray(im);ImageDraw.Draw(I).text((8,8),k+' green = independently defined exterior ground',fill='white',stroke_width=2,stroke_fill='black');proof.paste(I.resize((700,425)),(0,i*425))
 rows.append({'case':k,'groundPixels':int(ground.sum()),'lowerStaticPixels':int(roiStatic.sum()),'sourcePersonAreaFraction':float(np.mean(np.isin(lab,[11,12])[polyMask]))})
proof.crop((0,0,700,850)).save(out/'holdout-masks-1063-private.jpg',quality=94)
(out/'holdout-masks-1063-public.json').write_text(json.dumps({'rows':rows,'limits':'Source-only manually bounded pavement, dynamic-label erosion and estimated captured-grade ray intersection outside surveyed route. Uncertain semantic boundaries and elevation; evaluation only, never training.'},indent=2))
print(rows)
