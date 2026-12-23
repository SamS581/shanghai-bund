"""Refine six manually identified distant visitor cutouts with local GrabCut."""
import cv2,numpy as np,json,hashlib,sys
from PIL import Image,ImageOps
from pathlib import Path
im=ImageOps.exif_transpose(Image.open(sys.argv[1])).convert('RGB');s=im.width/1200
# Bounding boxes and explicit foreground/background sample points, in preview pixels.
cases=[
 ((124,564,160,659),[(143,574),(141,590),(141,603),(135,616),(140,632),(149,637),(135,648),(150,651)],[(126,570),(157,572),(128,627),(159,632),(144,650)]),
 ((187,562,226,659),[(205,573),(207,587),(206,603),(203,615),(205,631),(200,644),(211,648)],[(188,568),(224,572),(190,628),(223,634),(206,651)]),
 ((220,555,254,644),[(235,564),(237,579),(237,593),(235,613),(233,626),(240,633)],[(221,557),(253,560),(221,610),(251,630)]),
 ((421,556,452,640),[(437,565),(437,579),(438,591),(436,605),(433,621),(440,624)],[(422,558),(451,558),(423,608),(451,625)]),
 ((1037,570,1097,700),[(1058,583),(1056,601),(1058,615),(1060,634),(1062,659),(1064,680),(1083,657),(1088,668)],[(1038,571),(1095,575),(1038,669),(1095,691),(1078,690)]),
 ((686,562,718,629),[(700,571),(703,583),(703,592),(699,605),(698,615),(705,615)],[(687,563),(717,566),(687,606),(717,621)])
]
out=Path('public/models');meta=[]
for i,(box,fg,bg) in enumerate(cases):
 x0,y0,x1,y1=box;crop=im.crop(tuple(round(v*s) for v in box));rgb=np.asarray(crop).copy();h,w=rgb.shape[:2]
 mask=np.full((h,w),cv2.GC_PR_BGD,np.uint8)
 # Elliptical starting prior around the foreground seeds.
 for x,y in fg:cv2.circle(mask,(round((x-x0)*s),round((y-y0)*s)),round(6*s),cv2.GC_PR_FGD,-1)
 for x,y in fg:cv2.circle(mask,(round((x-x0)*s),round((y-y0)*s)),max(2,round(1.8*s)),cv2.GC_FGD,-1)
 for x,y in bg:cv2.circle(mask,(round((x-x0)*s),round((y-y0)*s)),round(3*s),cv2.GC_BGD,-1)
 mask[:2]=mask[-2:]=mask[:,:2]=mask[:,-2:]=cv2.GC_BGD
 try:cv2.grabCut(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),mask,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_MASK)
 except cv2.error as e:print(e);continue
 alpha=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype(np.uint8)
 # Retain largest linked human silhouette, remove background fragments.
 n,lab,stats,_=cv2.connectedComponentsWithStats(alpha)
 if n>1:alpha=np.where(lab==1+np.argmax(stats[1:,cv2.CC_STAT_AREA]),255,0).astype('uint8')
 alpha=cv2.GaussianBlur(alpha,(3,3),.65)
 pic=Image.fromarray(np.dstack((rgb,alpha)));pic=pic.crop(pic.getchannel('A').getbbox());aspect=pic.width/pic.height
 pic=pic.resize((round(384*aspect),384),Image.Resampling.LANCZOS);p=out/f'bund-visitor-{i+1}.webp';pic.save(p,quality=89,method=6)
 meta.append({'file':p.name,'aspect':aspect,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
Path('public/models/bund-visitor-manifest.json').write_text(json.dumps({'source':'Balon Greyjoy, 20191112 Bund walkway-2, CC0','source_sha256':hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),'files':meta},indent=2)+'\n')
