import cv2,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'lion-masks';out.mkdir(exist_ok=True)
# Approximate bounding rectangles manually inspected at 320x180.
boxes={12:(166,68,232,124),14:(148,61,235,129),16:(143,54,243,140),18:(129,44,252,156),20:(100,36,264,174),22:(70,27,280,180),24:(47,25,294,180),26:(24,20,305,180),28:(10,24,310,180),30:(0,24,310,180),32:(0,23,320,180),34:(45,30,320,180)}
# Conservative hand-traced outer envelopes from the 320x180 views.
# These cut static wall/window rails and pedestal areas connected by GrabCut.
polys={
12:[(166,108),(169,98),(178,94),(183,85),(186,76),(190,71),(201,69),(210,75),(214,84),(212,101),(222,108),(231,119),(219,123),(203,118),(190,113),(175,112)],
14:[(148,108),(154,96),(165,94),(173,89),(177,73),(183,64),(196,61),(207,66),(214,79),(214,100),(225,108),(235,122),(225,128),(210,126),(193,118),(177,114),(157,113)],
16:[(143,113),(150,104),(164,97),(173,89),(176,70),(181,59),(192,56),(202,55),(214,65),(219,78),(217,107),(229,116),(243,132),(237,139),(221,137),(203,133),(188,121),(165,119),(148,118)],
18:[(128,117),(133,110),(145,109),(150,100),(156,94),(160,77),(166,61),(170,52),(180,47),(190,47),(200,52),(208,65),(213,78),(214,107),(211,119),(225,126),(240,135),(247,146),(238,148),(225,149),(216,151),(203,142),(190,139),(177,132),(164,126),(149,127),(141,123),(132,124)],
20:[(101,123),(104,114),(115,109),(123,98),(136,91),(145,78),(152,65),(155,51),(168,42),(176,35),(185,36),(194,44),(202,47),(205,59),(207,68),(209,87),(211,104),(208,125),(216,132),(228,137),(249,145),(257,154),(258,161),(245,164),(225,158),(224,170),(220,180),(199,180),(183,168),(158,158),(143,148),(135,137),(123,140),(118,134),(108,134),(103,128)],
22:[(70,143),(82,137),(96,126),(108,117),(119,103),(130,91),(141,72),(145,53),(151,40),(163,30),(178,28),(193,34),(204,46),(211,61),(212,79),(217,98),(215,125),(229,144),(249,153),(269,165),(278,179),(76,180)],
24:[(54,150),(61,138),(79,132),(87,116),(100,108),(116,104),(131,100),(137,79),(147,59),(151,45),(160,38),(176,28),(185,28),(195,40),(208,48),(219,58),(228,72),(229,90),(227,110),(231,140),(242,155),(261,166),(283,179),(58,180)],
26:[(29,178),(35,165),(49,153),(64,145),(76,134),(88,117),(104,111),(123,111),(137,105),(142,86),(152,63),(160,45),(166,36),(181,27),(190,26),(201,32),(211,45),(224,54),(236,62),(250,68),(256,79),(250,97),(245,104),(246,136),(252,151),(274,170),(294,180),(29,180)],
28:[(10,180),(30,170),(48,161),(69,145),(82,132),(96,126),(116,120),(139,121),(150,104),(155,84),(167,66),(174,46),(189,37),(198,33),(210,40),(219,56),(233,62),(250,68),(267,78),(270,86),(263,103),(262,120),(250,124),(260,144),(262,169),(281,180),(10,180)]
}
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
 k=max(7,min(23,2*int((x1-x0)*.034)+1));b=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
 n,l,stats,_=cv2.connectedComponentsWithStats(b)
 if n>1:b=np.uint8(l==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA])))*255
 b=cv2.dilate(b,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(5,k//2*2-1),max(5,k//2*2-1))));b=np.minimum(mask,b)
 if i in polys:
  poly=np.zeros_like(b);cv2.fillPoly(poly,[np.array(polys[i],np.int32)*2],255)
  poly=cv2.dilate(poly,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
  b=np.minimum(b,poly)
 cv2.imwrite(str(out/f'{i:03d}-clean.png'),b)
 preview=cv2.cvtColor(img,cv2.COLOR_BGR2RGBA);preview[:,:,3]=mask;cv2.imwrite(str(out/f'{i:03d}-preview.png'),cv2.cvtColor(preview,cv2.COLOR_RGBA2BGRA))
 print(i,mask.sum()//255,flush=True)
