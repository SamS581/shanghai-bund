"""Approximate observed silhouette comparison in predefined tower-only
regions of two whole-photo reserved images. Extract actual RGB contrast
against each image's local sky, fill clock holes. Not an exact geometry-ID
mask; treat as diagnostic with the actual overlays."""
import cv2,numpy as np,json,sys
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'customs-measured-tower-618-actual';r=p/'west-landmarks-holdout-483'
# Crop includes shaft and roof above main podium; excludes most low foliage.
variant=sys.argv[1] if len(sys.argv)>1 else 'refined629';regions=[(226,163,301,287),(247,174,325,299)]
out=Image.new('RGB',(1000,600),(22,22,22));dr=ImageDraw.Draw(out);rows=[]
for i,(x0,y0,x1,y1) in enumerate(regions):
 key=f'customs-{i}';files=[r/(key+'-ref.png'),d/'baseline'/(key+'-dusk-oidn.png'),d/'candidate'/(key+'-dusk-oidn.png'),d/variant/(key+'-dusk-oidn.png')]
 if not all(f.exists() for f in files):continue
 masks=[]
 for j,f in enumerate(files):
  A=np.array(Image.open(f).convert('RGB'),dtype='f4')/255;crop=A[y0:y1,x0:x1]
  sky=np.median(np.concatenate([A[y0:y1,x0-18:x0-4],A[y0:y1,x1+4:x1+18]],axis=1),axis=1)
  dist=np.linalg.norm(crop-sky[:,None,:],axis=2);mask=(dist>.20).astype('u1');mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
  # Fill interior clock/small gaps by largest contour. Pole thin can
  # disconnect; retain actual small components near shaft center if present.
  cc,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);m=np.zeros_like(mask)
  if cc:
   largest=max(cc,key=cv2.contourArea);cv2.drawContours(m,[largest],-1,1,-1)
  masks.append(m.astype(bool))
  b=np.uint8(crop*255);b[m>0]=(b[m>0]*.45+np.array([38,235,102])*.55).astype('u1');im=Image.fromarray(b).resize((180,270));out.paste(im,(j*250+35,i*300+22));dr.text((j*250+5,i*300+4),['reserved photo','old geometry','upright trial',variant][j],fill='white')
 ref=masks[0]
 for name,m in zip(['old','upright',variant],masks[1:]):
  rows.append({'case':key,'variant':name,'silhouetteIoU':float(np.sum(ref&m)/max(1,np.sum(ref|m))),'referencePixels':int(ref.sum()),'candidatePixels':int(m.sum())})
out.save(d/(variant+'-silhouette-diagnostic-private.jpg'),quality=94);(d/(variant+'-silhouette-diagnostic-public.json')).write_text(json.dumps({'rows':rows,'limits':'Approximate image-derived silhouette from RGB contrast to local sky, not exact geometry pass; predefined regions, no fit. Can miss thin pole and include podium edge.'},indent=2));print(rows)
