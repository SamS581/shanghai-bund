"""Conservative native photo masks for actual upper Customs and HSBC
architecture. Two independent licensed daytime viewpoints; draw only confirmed
facade sections and exclude dials (separate day material), people, trees, sky,
neighbor facades, street signs. No reliance on generated imagery."""
import json,cv2,numpy as np
from PIL import Image,ImageOps
from pathlib import Path
p=Path('quality-pilot-387');out=p/'customs-hsbc-day-610';out.mkdir(exist_ok=True)
sources=[
 ('north2024','commons-day-568/customs-2024-2.jpg','commons-day-568/customs-2024-2-calibration-602-private.json','Nikolamikovic82 CC0',[
  ('customs',[(310,332),(315,324),(323,305),(325,269),(341,264),(356,270),(362,300),(369,309),(371,321),(383,334),(385,397),(404,405),(412,450),(434,463),(439,490),(449,509),(481,532),(480,580),(479,645),(439,645),(420,676),(380,683),(348,693),(316,705),(278,706),(232,718),(194,714),(194,556),(218,518),(260,509),(264,470),(291,462),(294,413),(305,404)],[(301,345,329,391),(340,339,384,388)]),
  ('hsbc',[(99,547),(133,532),(147,534),(171,552),(185,580),(190,615),(178,652),(160,672),(135,685),(103,687),(82,678),(83,624),(94,601)],[(83,615,111,636),(152,583,178,606)]) ]),
 ('south2019wide','commons-walk-572/hsbc-walk-3.jpg','commons-walk-572/hsbc-walk-3-calibration-609-private.json','Balon Greyjoy CC0',[
 ('customs',[(410,138),(421,137),(430,145),(432,160),(438,174),(443,183),(445,211),(449,242),(449,255),(455,260),(456,281),(466,282),(474,293),(474,309),(517,319),(518,333),(521,358),(521,463),(492,460),(467,460),(454,455),(405,455),(405,372),(395,361),(391,340),(381,330),(368,325),(365,314),(330,306),(330,297),(355,289),(359,283),(379,283),(379,274),(380,248),(383,225),(383,187),(393,181),(399,161),(406,158)],[(389,197,427,232),(432,202,448,235),(289,276,300,335),(383,309,392,350),(400,335,411,455)]),
 ('hsbc',[(0,234),(36,241),(38,225),(40,208),(51,195),(55,181),(68,172),(78,156),(101,146),(103,127),(109,119),(119,118),(121,101),(137,103),(138,121),(153,127),(157,140),(153,148),(174,167),(187,186),(196,199),(202,205),(214,208),(216,240),(217,256),(227,259),(226,297),(239,297),(245,311),(260,310),(276,315),(296,319),(320,326),(344,334),(365,342),(388,355),(396,366),(396,466),(0,465)],[(142,225,153,276),(354,408,368,472),(124,422,134,473),(102,380,115,465),(15,410,29,470),(186,276,194,338),(236,337,247,370),(281,320,294,361)]) ])]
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
