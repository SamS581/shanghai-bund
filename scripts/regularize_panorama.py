"""Analytic ground-depth mask and conservative foreground range priors
for the 2018 CC0 panorama. This is single-view geometry, not measured depth."""
import sys,json,cv2,numpy as np
from pathlib import Path
from PIL import Image
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
p=np.array(Image.open(out/'depth.webp').convert('RGB'));H,W=p.shape[:2];q=p[:,:,0].astype(np.uint16)*256+p[:,:,1];old=.35*np.exp(np.log(2000/.35)*q/65535.)
yy,xx=np.indices((H,W));u=xx/(W-1);v=yy/(H-1)
# Hand-inspected boundary of continuous unobstructed paving, avoiding
# photographed rail, planters and seated/walking visitors.
knots=np.array([[0,437],[50,442],[145,452],[220,447],[330,441],[400,431],[450,421],[490,418],[560,424],[630,429],[700,431],[780,435],[850,431],[930,432],[1000,434],[1100,434],[1180,445],[1260,454],[1325,430],[1375,474],[1420,428],[1480,423],[1520,427],[1560,431],[1600,437]],dtype=float)
knots[:,0]/=1600;knots[:,1]/=800
limit=np.interp(u,knots[:,0],knots[:,1]);ground=v>=limit
plane=1.65/np.maximum(np.sin(np.pi*(v-.5)),.001)
d=old.copy();d[ground]=plane[ground]
# Physically constrained foreground layers: the prominent low west railing
# and east visitor band are approximated as vertical radial strips. Derive
# their horizontal stand-off from the visible bottom contact and the
# estimated eye height, then keep vertical positions on the same plane.
contact=1.65/np.maximum(np.tan(np.pi*(limit-.5)),.015)
vertical=contact/np.maximum(np.cos(np.pi*(v-.5)),.1)
west=(u<.31)|(u>.935)
westTop=np.interp(u,[0,.09,.16,.25,.31,.92,.97,1],[.513,.507,.512,.507,.507,.505,.513,.513])
rail=west&(v>=westTop)&(v<limit)
# Source image shows a lamp around x=150 on the close west rail.
lamp=(u>.087)&(u<.102)&(v>.397)&(v<limit)
east=(u>.31)&(u<.90)
eastTop=np.interp(u,[.31,.35,.43,.50,.58,.65,.70,.74,.80,.83,.86,.90],[.505,.492,.493,.496,.487,.490,.494,.493,.518,.53,.516,.512])
crowd=east&(v>=eastTop)&(v<limit)
d[rail|lamp|crowd]=vertical[rail|lamp|crowd]
# Prevent a neural foreground depth leak into the trees/architecture behind
# the rail; beyond the near layer, use conservative minimum stand-offs.
remaining=~(ground|rail|lamp|crowd)
d[remaining&west&(v>.27)]=np.maximum(d[remaining&west&(v>.27)],14.)
d=np.clip(d,.35,2000)
packed=np.rint(np.log(d/.35)/np.log(2000/.35)*65535).astype(np.uint16)
geo=np.stack((packed>>8,packed&255,ground.astype(np.uint16)*255),-1).astype(np.uint8);Image.fromarray(geo).save(out/'ground-depth.webp',lossless=True,method=6)
# High-resolution photo source for the best local appearance. The existing
# normal study keeps its older compressed panorama for compatibility.
im=Image.open(src).convert('RGB');im.save(out/'bund-2018-hd.webp',quality=90,method=6)
meta={'source':'Greg Zaal, Shanghai Bund 2018, CC0','eyeHeightEstimate':1.65,'groundMaskPixels':int(ground.sum()),'totalPixels':int(ground.size),'minimumBackgroundDepthEstimate':14,'verticalStripPixels':int((rail|lamp|crowd).sum()),'knots':knots.tolist(),'warning':'Ground plane approximation; foreground depth and distant ranges remain inferred from one capture.'}
Path('data/reconstruction/panorama-ground.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
