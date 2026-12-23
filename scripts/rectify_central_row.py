"""Perspective-correct wall textures from Suicasmo's CC0 May 1 2025 images.
Visible surfaces only. Narrow occlusions are filled from reflected facade
regions when possible, otherwise masked or locally inpainted from neighbors.
"""
from PIL import Image,ImageOps,ImageDraw,ImageFilter,ImageChops
from pathlib import Path
import numpy as np,cv2,sys
root=Path(sys.argv[1]);out=Path('public/facades');out.mkdir(parents=True,exist_ok=True)
def rectify(k,preview,quad,dim,visible,holes):
 im=ImageOps.exif_transpose(Image.open(root/(k+'.jpg'))).convert('RGB');s=im.width/preview[0]
 mask=Image.new('L',im.size);dr=ImageDraw.Draw(mask)
 dr.polygon([(round(x*s),round(y*s)) for x,y in visible],fill=255);sil=mask.copy()
 for p in holes:dr.polygon([(round(x*s),round(y*s)) for x,y in p],fill=0)
 im.putalpha(mask.filter(ImageFilter.GaussianBlur(.55*s)))
 w,h=dim;dst=np.array([(0,0),(w,0),(w,h),(0,h)],float);src=np.array(quad)*s;A=[];b=[]
 for (x,y),(u,v) in zip(dst,src):
  A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 c=np.linalg.solve(A,b)
 r=im.transform(dim,Image.Transform.PERSPECTIVE,c,Image.Resampling.BICUBIC)
 allowed=sil.transform(dim,Image.Transform.PERSPECTIVE,c,Image.Resampling.BICUBIC)
 mirror=ImageOps.mirror(r);fill=ImageChops.multiply(ImageChops.subtract(allowed,r.getchannel('A')),mirror.getchannel('A'))
 mirror.putalpha(fill);r.alpha_composite(mirror)
 # Fill only remaining small internal obstructions from their local pixels.
 # Keep out-of-frame and true silhouette regions transparent.
 arr=np.asarray(r).copy();a=np.asarray(allowed);miss=((arr[:,:,3]<235)&(a>245)).astype('uint8')*255
 if miss.any():
  painted=cv2.inpaint(arr[:,:,:3],miss,5,cv2.INPAINT_TELEA)
  small=cv2.distanceTransform(miss,cv2.DIST_L2,3)<26;use=(miss>0)&small
  arr[use,:3]=painted[use];arr[use,3]=255
 Image.fromarray(arr).save(out/(k+'-facade.webp'),quality=89,method=6)
 print(k,dim,'visible',round(float((arr[:,:,3]>127).mean()),3),flush=True)
# Communications art deco tower: the source crops lower side edges.
rectify('communications',(667,1000),[(85,120),(526,115),(704,993),(-37,993)],(900,1296),
 [(0,985),(0,369),(25,278),(73,243),(117,261),(118,294),(199,294),(205,259),(235,256),(238,184),(272,161),(298,161),(308,115),(320,161),(351,166),(380,185),(385,258),(418,279),(495,297),(501,259),(541,237),(594,273),(666,666),(666,982)],
 [[(92,535),(173,536),(169,997),(88,997)],[(0,970),(667,970),(667,1000),(0,1000)]])
# Russo front wall, excluding the ornamented roof silhouette handled in geometry.
rectify('russo',(1000,667),[(105,188),(926,182),(980,646),(51,646)],(1400,720),
 [(105,188),(926,182),(980,646),(51,646)], [[(741,237),(775,237),(838,646),(731,646)],[(847,513),(880,513),(884,647),(846,647)],[(921,590),(960,590),(980,646),(921,646)]])
# Bank of Taiwan: keep the modern bank sign, avoid the adjacent building.
rectify('taiwan',(667,1000),[(90,201),(517,155),(601,930),(48,937)],(768,1180),
 [(90,201),(517,155),(536,306),(554,449),(601,930),(48,937),(62,511),(68,361)],
 [[(96,761),(145,761),(145,937),(96,937)],[(76,860),(593,850),(601,937),(48,937)]])
# North China Daily News: upper pavilions excluded from the primary planar wall.
rectify('daily-news',(667,1000),[(190,248),(494,160),(557,978),(108,988)],(768,1480),
 [(190,248),(494,160),(509,317),(557,978),(108,988),(140,694),(155,447)],
 [[(229,612),(310,612),(307,982),(200,982)],[(111,957),(557,950),(557,988),(108,988)]])
# Chartered Bank front; roof crown receives separate silhouette and backing.
rectify('chartered',(1000,667),[(220,48),(815,111),(861,649),(191,650)],(1200,980),
 [(216,96),(369,108),(368,57),(532,55),(686,99),(684,144),(831,174),(861,649),(191,650)],
 [[(191,620),(862,618),(862,650),(191,650)]])
# Palace hotel main street-facing wall, including the photographed corner bay.
rectify('palace',(667,1000),[(126,348),(496,296),(559,950),(74,946)],(800,1260),
 [(126,348),(496,296),(515,420),(559,950),(74,946)],
 [[(152,855),(193,855),(193,947),(152,947)],[(74,924),(559,924),(559,950),(74,950)]])
# Yokohama Specie Bank white stone facade; left tree is excluded.
rectify('yokohama',(667,1000),[(120,327),(548,163),(609,969),(62,945)],(1024,1280),
 [(120,327),(548,163),(565,300),(609,969),(62,945),(82,700)],
 [[(120,327),(204,300),(190,380),(118,397)],[(225,775),(267,775),(260,960),(224,960)],[(480,844),(509,844),(511,964),(478,964)]])
