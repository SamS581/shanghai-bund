"""Native CC0 daytime photograph at northern route endpoint; manual trained
roof boundary with local color-based edge refinement. This explicitly excludes
clouds from the skyline alpha rather than embedding distorted sky geometry."""
import numpy as np,cv2,json
from PIL import Image,ImageOps
from pathlib import Path
cv2.setNumThreads(2);p=Path('quality-pilot-387');out=p/'native-day-north-397';out.mkdir(exist_ok=True);s=next(r for r in json.load(open(p/'assets/day/gps-calibration-392.json'))['sources'] if r['sourceIndex']==0)
im=ImageOps.exif_transpose(Image.open(p/'assets/day'/s['source'])).convert('RGB');W,H=2400,1068;I=np.asarray(im.resize((W,H),Image.Resampling.LANCZOS));a=cv2.resize(I,(1200,534),interpolation=cv2.INTER_AREA)
mask=np.zeros((534,1200),'u1')
def poly(P,val=255):cv2.fillPoly(mask,[np.asarray(P,'i4')],val)
# source-native visible lower skyline and actual bank contour.
poly([(0,448),(44,441),(50,432),(62,430),(76,447),(119,448),(128,400),(133,382),(193,378),(202,353),(213,345),(224,320),(229,337),(241,359),(261,355),(280,348),(295,341),(307,336),(319,340),(332,349),(347,349),(355,356),(366,355),(390,329),(401,323),(409,329),(421,324),(434,331),(448,347),(460,380),(479,400),(480,321),(504,318),(507,397),(525,395),(537,411),(563,406),(580,382),(585,287),(602,284),(618,293),(624,381),(639,289),(652,286),(682,281),(698,359),(710,351),(714,326),(732,334),(747,332),(747,318),(768,322),(779,328),(801,323),(821,330),(827,370),(848,381),(863,347),(867,323),(883,321),(900,326),(917,340),(934,365),(947,373),(949,391),(962,395),(971,426),(988,429),(997,414),(1016,409),(1030,423),(1046,423),(1060,414),(1074,426),(1086,430),(1094,431),(1113,425),(1128,430),(1144,440),(1150,446),(1170,446),(1200,447),(1200,477),(900,480),(650,480),(400,473),(150,470),(0,468)])
# Shanghai Tower and SWFC visible upper facade; preserve distinctive aperture.
poly([(744,150),(772,148),(778,220),(779,271),(785,324),(791,354),(740,354),(743,275)])
poly([(656,243),(694,239),(695,286),(701,371),(645,371),(646,284)])
poly([(663,251),(685,249),(683,266),(665,268)],0)
# Pearl antenna, upper/lower spheres and central support.
poly([(378,39),(380,39),(377,85),(378,89),(376,142),(377,150),(375,192),(390,198),(395,210),(393,221),(383,231),(380,327),(375,357),(389,367),(389,384),(380,397),(347,397),(342,384),(346,366),(356,354),(357,231),(348,222),(348,205),(361,191),(366,151),(365,146),(370,134),(373,87)])
# Refine only an edge band around manually source-grounded outline; no
# unbounded cloud segmentation, and keep thin antenna independently.
er=cv2.erode(mask,np.ones((7,7),'u1'));di=cv2.dilate(mask,np.ones((7,7),'u1'));g=np.full(mask.shape,cv2.GC_BGD,'u1');g[di>0]=cv2.GC_PR_BGD;g[mask>0]=cv2.GC_PR_FGD;g[er>0]=cv2.GC_FGD
bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64);cv2.grabCut(a,g,None,bg,fg,2,cv2.GC_INIT_WITH_MASK);good=(g==cv2.GC_FGD)|(g==cv2.GC_PR_FGD);good[:192,370:381]|=mask[:192,370:381]>0
alpha=cv2.resize(good.astype('u1')*255,(W,H),interpolation=cv2.INTER_LINEAR)
Image.fromarray(np.dstack([I,alpha])).save(out/'day-north-color.png',compress_level=4);print('opaque',int((alpha>127).sum()))
