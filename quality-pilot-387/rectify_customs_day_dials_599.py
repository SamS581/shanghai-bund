"""Rectify observed clockwise dial cardinal points from two licensed daytime
photographs. Color normalized to approximate reflective dial material; no
invented markings or nighttime radiance. Keep exact native-source attribution."""
import cv2,numpy as np,json
from PIL import Image,ImageOps
from pathlib import Path
p=Path('quality-pilot-387');out=p/'customs-day-dials-599';out.mkdir(exist_ok=True)
# Order: twelve, three, six, nine o'clock on visible outer dial rim.
spec={
'east':('commons-day-568/customs-2024-2.jpg',(600,800),[(320.5,345.4),(326.8,364.2),(315.5,386.4),(304.6,367.4)],'Nikolamikovic82; CC0 1.0'),
'north':('commons-day-568/customs-2024-2.jpg',(600,800),[(359.7,342.9),(379.3,365.8),(367.6,384.3),(343.1,359.7)],'Nikolamikovic82; CC0 1.0'),
'south':('commons-walk-572/hsbc-walk-1.jpg',(1200,800),[(316,176.5),(331,192),(316,208),(301,191)],'Balon Greyjoy; CC0 1.0')}
N=256;q=np.array([[127.5,0],[255,127.5],[127.5,255],[0,127.5]],'f4');y,x=np.mgrid[:N,:N];mask=((x-127.5)**2+(y-127.5)**2<=127.5**2)
rep={}
for name,(src,size,pts,credit) in spec.items():
 I=np.asarray(ImageOps.exif_transpose(Image.open(p/src)).convert('RGB'));h,w=I.shape[:2];u=np.array(pts,'f4')*np.array([w/size[0],h/size[1]],'f4')
 T=cv2.getPerspectiveTransform(u,q);rgb=cv2.warpPerspective(I,T,(N,N),flags=cv2.INTER_CUBIC)
 # daylight actual photographed shadows/color cast, but approximate physical albedo via luminance.
 # retain authentic dark hands, roman numerals, mullions; diffuse base neutral stone/opal color.
 gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)/255.;low,high=np.percentile(gray[mask],[5,93]);g=np.clip((gray-low)/(high-low),0,1);g=.09+.70*g
 # approximate warm-neutral sRGB albedo, no claim of calibrated material reflectance
 albedo=np.uint8(np.clip(g[:,:,None]*np.array([1.0,.99,.96])[None,None,:],0,1)*255)
 alpha=np.uint8(mask*255)
 Image.fromarray(np.dstack([rgb,alpha])).save(out/f'{name}-observed.png');Image.fromarray(np.dstack([albedo,alpha])).save(out/f'{name}-day-albedo.png')
 rep[name]={'source':src,'credit':credit,'nativeImageSize':[w,h],'nativeCardinalsPx':u.tolist(),'rawWidthPx':float(np.linalg.norm(u[1]-u[3])),'rawHeightPx':float(np.linalg.norm(u[0]-u[2])),'outputSize':N,'limits':'Manual approximate cardinal point rectification; reflective material is contrast-normalized source, not measured albedo. Clock hand time fixed at actual exposure.'}
(out/'report.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
