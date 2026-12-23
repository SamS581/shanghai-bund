import cv2,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'lion-masks';out.mkdir(exist_ok=True)
# Approximate bounding rectangles manually inspected at 320x180.
boxes={12:(171,54,320,158),14:(141,52,315,158),16:(116,46,305,168),18:(88,46,285,176),20:(82,47,274,176),22:(83,47,276,176),24:(83,47,276,176),26:(102,46,300,178),28:(141,46,320,179),30:(201,45,320,179)}
for i,(x0,y0,x1,y1) in boxes.items():
 p=root/'lion-frames'/f'{i:03d}.jpg';img=cv2.resize(cv2.imread(str(p)),(640,360),interpolation=cv2.INTER_AREA);x0*=2;x1*=2;y0*=2;y1*=2
 seed=np.full(img.shape[:2],cv2.GC_BGD,np.uint8);seed[y0:y1,x0:x1]=cv2.GC_PR_FGD
 g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY);hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
 dark=(g<105)&(seed==cv2.GC_PR_FGD);dark=cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
 seed[dark]=cv2.GC_FGD
 # Pale stone outside the central silhouette is probable background, but
 # specular bronze highlights must not be hard-excluded.
 seed[(g>160)&(seed==cv2.GC_PR_FGD)]=cv2.GC_PR_BGD
 cv2.grabCut(img,seed,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_MASK)
 mask=np.uint8((seed==cv2.GC_FGD)|(seed==cv2.GC_PR_FGD))*255
 n,l,stats,_=cv2.connectedComponentsWithStats(mask)
 if n>1:mask=np.uint8(l==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA])))*255
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 cv2.imwrite(str(out/f'{i:03d}.png'),mask)
 # Remove the thin background window grilles and wall seams attached to
 # the bronze silhouette; retain only the largest opened/dilated component.
 clean=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23)))
 n,l,stats,_=cv2.connectedComponentsWithStats(clean)
 if n>1:clean=np.uint8(l==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA])))*255
 clean=cv2.dilate(clean,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)));clean=np.minimum(mask,clean);clean=cv2.morphologyEx(clean,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
 cv2.imwrite(str(out/f'{i:03d}-clean.png'),clean)
 preview=cv2.cvtColor(img,cv2.COLOR_BGR2RGBA);preview[:,:,3]=mask;cv2.imwrite(str(out/f'{i:03d}-preview.png'),cv2.cvtColor(preview,cv2.COLOR_RGBA2BGRA))
 print(i,mask.sum()//255,flush=True)
