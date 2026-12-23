"""Rectify night photographs; no fabricated lighting, sky or moving traffic.
Sources: Chainwit. (Telegraph 02, CC BY 4.0); Suicasmo (BOC 2025-05-03, CC0).
"""
from PIL import Image,ImageOps,ImageDraw,ImageFilter,ImageChops
from pathlib import Path
import numpy as np,sys
def rectify(path,dest,preview,quad,size,visible,holes):
 im=ImageOps.exif_transpose(Image.open(path)).convert('RGB');scale=im.width/preview[0]
 mask=Image.new('L',im.size,0);d=ImageDraw.Draw(mask)
 d.polygon([(round(x*scale),round(y*scale)) for x,y in visible],fill=255);silhouette=mask.copy()
 for poly in holes:d.polygon([(round(x*scale),round(y*scale)) for x,y in poly],fill=0)
 im.putalpha(mask.filter(ImageFilter.GaussianBlur(.8*scale)))
 w,h=size;dst=np.array([(0,0),(w,0),(w,h),(0,h)],float);src=np.array(quad)*scale
 A=[];b=[]
 for (x,y),(u,v) in zip(dst,src):
  A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 coef=np.linalg.solve(A,b);result=im.transform(size,Image.Transform.PERSPECTIVE,coef,Image.Resampling.BICUBIC)
 allowed=silhouette.transform(size,Image.Transform.PERSPECTIVE,coef,Image.Resampling.BICUBIC)
 mirror=ImageOps.mirror(result);fill=ImageChops.multiply(ImageChops.subtract(allowed,result.getchannel('A')),mirror.getchannel('A'))
 mirror.putalpha(fill);result.alpha_composite(mirror);result.save(dest,'WEBP',quality=88,method=6)
root=Path(sys.argv[1])
rectify(root/'telegraph-2024/02.jpg','public/facades/telegraph-night.webp',(1200,900),
 [(225,245),(957,245),(1006,714),(171,715)],(1152,779),
 [(225,245),(957,245),(1006,714),(171,715)],
 [[(424,338),(494,338),(491,715),(434,715)],[(168,702),(1012,702),(1012,739),(168,739)]])
rectify(root/'originals/boc-20250503.jpg','public/facades/bank-of-china-night.webp',(667,1000),
 [(121,-6),(507,116),(689,1001),(-7,1000)],(640,1536),
 [(0,992),(98,176),(139,175),(183,26),(435,105),(446,145),(477,247),(535,278),(666,900),(666,999)],
 [[(231,0),(510,0),(557,154),(492,214),(432,157),(322,112),(280,87)],[(307,612),(401,612),(405,716),(360,732),(354,999),(313,999),(318,728),(307,724)]])
# Occluded upper Bank of China stonework has a documented daytime photograph.
# Fill missing night pixels with color-scaled day appearance, not invented night
# lighting. Keep the day facade's explicit silhouette.
day=Image.open('public/facades/bank-of-china-facade.webp').convert('RGBA')
night=Image.open('public/facades/bank-of-china-night.webp').convert('RGBA')
a=np.array(day);b=np.array(night);good=(a[:,:,3]>240)&(b[:,:,3]>240)&(a[:,:,:3].mean(2)>55)&(a[:,:,:3].mean(2)<220)&(b[:,:,:3].mean(2)>30)&(b[:,:,:3].mean(2)<235)
ratio=np.clip(np.median(b[good,:3],axis=0)/np.maximum(np.median(a[good,:3],axis=0),1),.18,1.35)
a[:,:,:3]=np.clip(a[:,:,:3]*ratio,0,255).astype('uint8')
fallback=Image.fromarray(a);night.putalpha(ImageChops.multiply(day.getchannel('A'),night.getchannel('A')))
fallback.alpha_composite(night);fallback.save('public/facades/bank-of-china-night.webp','WEBP',quality=88,method=6)
print('Day-sourced fill color scale',ratio.tolist())
