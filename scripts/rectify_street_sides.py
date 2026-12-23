"""Rectify visible side-wall patches from Suicasmo's 2025 CC0 oblique street photo."""
from PIL import Image,ImageOps,ImageDraw,ImageFilter
import numpy as np,sys
from pathlib import Path
im=ImageOps.exif_transpose(Image.open(sys.argv[1])).convert('RGB');s=im.width/1200
def render(name,quad,poly,dim,holes=()):
 m=Image.new('L',im.size);d=ImageDraw.Draw(m)
 d.polygon([(round(x*s),round(y*s)) for x,y in poly],fill=255)
 for q in holes:d.polygon([(round(x*s),round(y*s)) for x,y in q],fill=0)
 tex=im.copy();tex.putalpha(m.filter(ImageFilter.GaussianBlur(.6*s)))
 w,h=dim;dst=np.array([(0,0),(w,0),(w,h),(0,h)],float);src=np.array(quad)*s;A=[];b=[]
 for (x,y),(u,v) in zip(dst,src):
  A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 coef=np.linalg.solve(A,b);r=tex.transform(dim,Image.Transform.PERSPECTIVE,coef,Image.Resampling.BICUBIC)
 r.save('public/facades/'+name+'-south.webp',quality=90,method=6)
# Taiwan south-facing partial wall, from left cropped edge to southeast corner.
render('taiwan',[(0,318),(369,237),(340,753),(0,765)],[(0,317),(369,237),(361,444),(340,753),(0,765)],(1024,720))
# AIA upper south side, the foreground bank hides the lower part.
render('daily-news',[(247,179),(548,119),(535,472),(239,521)],[(247,179),(548,119),(549,218),(536,349),(494,329),(437,276),(370,239),(247,269)],(1100,920))
