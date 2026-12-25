"""Daylight appearance from licensed J. Patrick Fischer 4 Jan 2012 photo,
original 4272x2848. Nine two-level window correspondences measured in the
source, source-visible stone and glazing only. Historical daytime reference,
not guaranteed current condition. Reserved correspondences are independent
of homography fitting, not a whole-photo validation."""
from pathlib import Path
import cv2,numpy as np,json,hashlib
from PIL import Image,ImageDraw
p=Path('quality-pilot-387'); d=p/'daylight-west-781'; m=json.load(open(p/'white-facade-front-707/window-axes-708-private.json'));t=json.load(open(p/'white-facade-front-707/front-native-710-private.json'));n=np.array(m['windowAxesAlongM']);Y=[m['upperWindowCenterY'],m['lowerWindowCenterY']]
W=np.array([[k,y] for y in Y for k in n],np.float32)
# Center of dark glazing. Two rows; manually marked on native pixel grid.
uv=np.array([[2681,1555],[2704,1555],[2728,1554],[2752,1553],[2776,1553],[2801,1553],[2825,1552],[2850,1551],[2874,1550],
[2682,1594],[2705,1593],[2729,1592],[2753,1592],[2777,1591],[2802,1590],[2826,1589],[2850,1588],[2875,1587]],np.float32)
# Reserve two windows each row, after fit use all measured points.
te=np.array([2,6,11,15]);tr=np.array([i for i in range(len(W)) if i not in te]); H,_=cv2.findHomography(W[tr],uv[tr]);pred=cv2.perspectiveTransform(W[None],H)[0];err=np.linalg.norm(pred-uv,axis=1);H,_=cv2.findHomography(W,uv)
src=d/'fischer-2012-view3.jpg';img=np.asarray(Image.open(src).convert('RGB'));assert img.shape[:2]==(2848,4272);assert hashlib.sha1(src.read_bytes()).hexdigest()=='c00d39cf8ee4c4e5953457e596b7ff173a67f48d'
n0,n1=t['alongRangeM']; y0,y1=t['heightRangeM'];w,h=512,640;X,Y=np.meshgrid(np.linspace(n0,n1,w,endpoint=False)+(n1-n0)/(2*w),np.linspace(y1,y0,h,endpoint=False)-(y1-y0)/(2*h));P=np.stack([X,Y],-1).astype('f4');U=cv2.perspectiveTransform(P,H);rgba=cv2.remap(img,U[...,0],U[...,1],cv2.INTER_CUBIC)
# Avoid inexact roof slits and the bottom where a different promenade
# occludes the front. Keep only real photo color in interior facade area.
inside=(U[...,0]>2661)&(U[...,0]<2894)&(U[...,1]>1518)&(U[...,1]<1696)
alpha=np.uint8(np.clip(cv2.distanceTransform(inside.astype('u1'),cv2.DIST_L2,3)/10,0,1)*255)
Image.fromarray(np.dstack([rgba,alpha])).save(d/'actual-white-day-781-rgba.png')
crop=Image.fromarray(img).crop((2640,1490,2910,1720)).resize((1080,920));dr=ImageDraw.Draw(crop)
for i,(x,y) in enumerate(uv):
 a=(x-2640)*4;b=(y-1490)*4;c='lime' if i in te else 'yellow';dr.ellipse((a-4,b-4,a+4,b+4),outline=c,width=2)
crop.save(d/'white-source-landmarks-private.jpg',quality=92)
rep={'source':'2012 Bund Shanghai-3.jpg, J. Patrick Fischer, 4 January 2012, CC BY-SA 4.0','sourcePage':'https://commons.wikimedia.org/wiki/File:2012_Bund_Shanghai-3.jpg','sourceOriginal':'https://upload.wikimedia.org/wikipedia/commons/1/10/2012_Bund_Shanghai-3.jpg','sourceSHA1':hashlib.sha1(src.read_bytes()).hexdigest(),'sourceSize':[4272,2848],'trainingLandmarks':len(tr),'reservedLandmarks':len(te),'reservedMedianPx':float(np.median(err[te])),'reservedMaxPx':float(err[te].max()),'trainedMedianPx':float(np.median(err[tr])),'nonzeroAtlasPixels':int((alpha>0).sum()),'sourceWidthApproxPx':233,'sourceHeightApproxPx':178,'limits':'Historic 2012 photograph after building construction; direct appearance from opposite river bank, limited native detail. Does not verify present condition. Reserved feature tests on one photo, no whole-photo daylight holdout. Avoid roof slits, lower railing and people. Derivative texture CC BY-SA 4.0.'};(d/'white-day-781-public.json').write_text(json.dumps(rep,indent=2));print(rep)
