"""Rectify three actual landmark photographs; mask street furniture/sky.
Input directory contains named original JPGs from the documented CC sources.
Coordinates manually selected on fixed-width/height source previews (Pillow).
"""
import sys, math
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFilter,ImageChops
import numpy as np
root=Path(sys.argv[1]);out=Path('public/facades')
def rectify(file,dest,preview,quad,size,visible=None,holes=()):
 im=ImageOps.exif_transpose(Image.open(root/file)).convert('RGB')
 scale=im.width/preview[0]
 mask=Image.new('L',im.size,255 if visible is None else 0);draw=ImageDraw.Draw(mask)
 if visible is not None:draw.polygon([(round(x*scale),round(y*scale)) for x,y in visible],fill=255)
 silhouette=mask.copy()
 for poly in holes:draw.polygon([(round(x*scale),round(y*scale)) for x,y in poly],fill=0)
 mask=mask.filter(ImageFilter.GaussianBlur(.7*scale));im.putalpha(mask)
 w,h=size;dst=np.array([(0,0),(w,0),(w,h),(0,h)],float);src=np.array(quad,float)*scale
 A=[];b=[]
 for (x,y),(u,v) in zip(dst,src):
  A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 coeff=np.linalg.solve(A,b)
 result=im.transform(size,Image.Transform.PERSPECTIVE,coeff,Image.Resampling.BICUBIC)
 # Fill obscured regions only from the opposite corresponding facade area
 # when the mirrored source actually contains pixels. Preserve the silhouette.
 allowed=silhouette.transform(size,Image.Transform.PERSPECTIVE,coeff,Image.Resampling.BICUBIC)
 mirror=ImageOps.mirror(result)
 fill=ImageChops.multiply(ImageChops.subtract(allowed,result.getchannel('A')),mirror.getchannel('A'))
 mirror.putalpha(fill);result.alpha_composite(mirror)
 if dest.startswith('bank-of-china'):
  # Remove small sky wedges at the outline, without removing blue window
  # pixels inside the facade. This is a per-pixel edge/sky classification.
  arr=np.array(result);alpha=result.getchannel('A')
  edge=np.asarray(alpha.filter(ImageFilter.MinFilter(55)))<240
  r,g,b=arr[:,:,:3].astype(int).transpose(2,0,1)
  top=np.arange(arr.shape[0])[:,None]<arr.shape[0]*.35
  sky=(b-r>20)&(b-g>8)&edge&top
  arr[sky,3]=0;result=Image.fromarray(arr)
 result.save(out/dest,'WEBP',quality=88,method=6)
# 2016 CC BY 2.0 photos by xiquinhosilva.
rectify('147298490.jpg','merchants-facade.webp',(1000,767),
 [(190,219),(923,220),(924,660),(189,659)],(1152,696),
 holes=[[(765,324),(804,324),(811,663),(770,663)],[(443,600),(510,600),(510,621),(443,621)],[(854,453),(905,453),(905,537),(854,537)],[(166,620),(205,620),(205,662),(166,662)]])
rectify('147298491.jpg','telegraph-facade.webp',(1000,668),
 [(282,164),(820,166),(823,528),(277,529)],(1152,779),
 holes=[[(351,341),(369,341),(371,530),(353,530)],[(395,347),(417,347),(428,530),(405,530)],[(772,249),(854,213),(854,382),(781,399)]])
# 2025 CC0 photograph by Suicasmo; silhouette and foreground lamp mask.
rectify('boc-20250501.jpg','bank-of-china-facade.webp',(667,1000),
 [(200,145),(518,36),(595,970),(43,945)],(640,1536),
 visible=[(43,945),(170,291),(214,275),(240,135),(454,69),(473,142),(500,142),(529,181),(595,970)],
 holes=[[(247,691),(324,690),(324,734),(294,734),(280,951),(258,951),(271,734),(247,734)],[(35,931),(117,932),(117,974),(35,974)],[(474,945),(598,944),(598,995),(474,995)]])
