"""Conservative native photo masks for actual upper Customs and HSBC
architecture. Two independent licensed daytime viewpoints; draw only confirmed
facade sections and exclude dials (separate day material), people, trees, sky,
neighbor facades, street signs. No reliance on generated imagery."""
import json,cv2,numpy as np
from PIL import Image,ImageOps
from pathlib import Path
p=Path('quality-pilot-387');out=p/'customs-hsbc-day-603';out.mkdir(exist_ok=True)
sources=[
 ('north2024','commons-day-568/customs-2024-2.jpg','commons-day-568/customs-2024-2-calibration-602-private.json','Nikolamikovic82 CC0',[
  ('customs',[(310,332),(315,324),(323,305),(325,269),(341,264),(356,270),(362,300),(369,309),(371,321),(383,334),(385,397),(404,405),(412,450),(434,463),(439,490),(449,509),(481,532),(480,580),(479,645),(439,645),(420,676),(380,683),(348,693),(316,705),(278,706),(232,718),(194,714),(194,556),(218,518),(260,509),(264,470),(291,462),(294,413),(305,404)],[(301,345,329,391),(340,339,384,388)]),
  ('hsbc',[(99,547),(133,532),(147,534),(171,552),(185,580),(190,615),(178,652),(160,672),(135,685),(103,687),(82,678),(83,624),(94,601)],[(83,615,111,636),(152,583,178,606)]) ]),
 ('south2019','commons-walk-572/hsbc-walk-1.jpg','commons-walk-572/hsbc-walk-1-calibration-597-private.json','Balon Greyjoy CC0',[
  ('customs',[(315,120),(328,115),(345,124),(350,150),(358,160),(360,207),(364,215),(365,258),(380,273),(414,299),(423,356),(419,452),(401,474),(340,478),(306,458),(303,346),(293,334),(295,269),(295,216),(297,161),(309,147)],[(299,175,334,209),(342,181,359,215)]),
  ('hsbc',[(3,76),(23,71),(39,91),(58,112),(79,145),(101,165),(106,217),(115,247),(111,282),(93,302),(72,314),(43,328),(8,330)],[(31,198,52,245)]) ])]
rows=[]
for key,path,cal,credit,spec in sources:
 m=json.load(open(p/cal));assert m['candidate'];I=np.array(ImageOps.exif_transpose(Image.open(p/path)).convert('RGB'));H,W=I.shape[:2];w,h=m['size'];scale=np.array([W/w,H/h]);fx,fy=m['K'][0][0],m['K'][1][1];cx,cy=m['K'][0][2],m['K'][1][2]
 for name,poly,holes in spec:
  mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.rint(np.array(poly)*scale).astype('i4')],255)
  for a,b,c,d in holes:cv2.rectangle(mask,tuple(np.rint(np.array([a,b])*scale).astype('i4')),tuple(np.rint(np.array([c,d])*scale).astype('i4')),0,-1)
  a=np.clip(cv2.distanceTransform(mask,cv2.DIST_L2,3)/(4*min(scale)),0,1);A=np.dstack([I,np.uint8(np.rint(a*255))])
  # crop source image to bbox, preserving calibrated principal point and native pixels.
  yy,xx=np.where(mask>0);x0=max(0,int(xx.min())-4);x1=min(W,int(xx.max())+5);y0=max(0,int(yy.min())-4);y1=min(H,int(yy.max())+5);A=A[y0:y1,x0:x1];cw,ch=x1-x0,y1-y0
  # Keep high native detail while limiting extremely large masked crops.
  if max(cw,ch)>1800:
   k=1800/max(cw,ch);A=cv2.resize(A,(round(cw*k),round(ch*k)),interpolation=cv2.INTER_AREA)
  f=out/f'{key}-{name}.png';Image.fromarray(A).save(f,compress_level=4)
  rows.append(dict(key=f'{key}-{name}',target=name,mode='day',sourceFile=str(f),sourceAttribution=credit,sourceOriginal=path,imageSize=[A.shape[1],A.shape[0]],intrinsicsNormalized=[fx*scale[0]/cw,fy*scale[1]/ch,(cx*scale[0]-x0)/cw,(cy*scale[1]-y0)/ch],rotationWorldToCamera=m['R'],cameraWorldM=m['cameraWorldM'],sourceNativeMaskedPixels=int((mask>0).sum()),limits='Approximate source mask and calibration; visibility gate is synthetic physical scene geometry, not independent observed depth.'))
(out/'manifest.json').write_text(json.dumps({'sources':rows},indent=2));print([(r['key'],r['imageSize'],r['sourceNativeMaskedPixels']) for r in rows])
