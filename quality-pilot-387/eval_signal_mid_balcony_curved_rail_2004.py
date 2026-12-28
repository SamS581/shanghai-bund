"""Fixed source-defined static rail/curb region comparison. Avoid moving
people and open water as much as possible; source/raw actual physical
renderer colors, uncertain pose/exposure, not a lifelike realism score."""
import cv2,numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
boxes={60:(0,570,250,580),61:(100,650,300,510),64:(130,310,230,355)}
polys={
 60:[(0,431),(72,416),(133,421),(184,441),(229,456),(300,435),(408,397),(474,373),(474,420),(380,466),(270,506),(243,512),(180,475),(92,471),(0,491)],
 61:[(235,390),(540,390),(540,454),(264,460),(246,436)],
 64:[(215,286),(268,291),(268,314),(218,312)]
}
rep=[]
for i in [60,61,64]:
 part='reserve'if i==64 else'training';x0,x1,y0,y1=boxes[i];src=cv2.resize(cv2.imread(str(R/f'mid-balcony-angled-stair-{part}{i}-private.jpg')),(800,600),interpolation=cv2.INTER_AREA)[y0:y1,x0:x1].astype(np.float32)/255
 mask=np.zeros(src.shape[:2],np.uint8);cv2.fillPoly(mask,[np.array(polys[i])-np.array([x0,y0])],1);m=mask.astype(bool)
 r={'part':part,'ordinal':len(rep)+1,'fixedSourcePixels':int(m.sum())}
 for tag in ['prior','front-guard','rear-panel','edge']:
  f=R/f'mid-balcony-rail-{part}{i}-{tag}-private.png'
  if not f.exists():continue
  im=cv2.imread(str(f));assert im is not None;im=cv2.resize(im,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA).astype(np.float32)/255
  err=np.abs(im-src)[m];r[tag]={'meanAbsRGBError':float(err.mean()),'medianAbsRGBError':float(np.median(err)),'staticRegionDarkPixelFraction':float((im[m].mean(1)<.25).mean())}
 rep.append(r)
print(json.dumps(rep,indent=2))
