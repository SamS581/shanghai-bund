"""Create permanent architectural wall patches from Soramimi's 2015 CC BY-SA
4.0 promenade photos 009 and 010. Coordinates refer to explicit resized crops,
not another downloaded version. Occluded flagpoles are masked/inpainted; all
textures retain CC BY-SA 4.0.
"""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
def crop(i,rect,size):
 file=a.input/f'{i:03}.jpg';im=Image.open(file).convert('RGB');w,h=im.size;i0,j0,i1,j1=rect
 im=im.crop((int(w*i0),int(h*j0),int(w*i1),int(h*j1)));im.thumbnail(size,Image.Resampling.LANCZOS)
 return np.array(im)
bank=crop(9,(.63,0,1,.62),(800,1000));peace=crop(10,(.09,.13,.25,.63),(700,1000))
def warp(im,q,size):
 w,h=size;M=cv2.getPerspectiveTransform(np.float32(q),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
 return cv2.warpPerspective(im,M,size,flags=cv2.INTER_CUBIC)
def remove_lines(im,lines):
 mask=np.zeros(im.shape[:2],'uint8')
 for a,b,width in lines:cv2.line(mask,a,b,255,width)
 return cv2.inpaint(im,mask,6,cv2.INPAINT_TELEA)
def save(name,im):
 file=a.out/(name+'.webp');Image.fromarray(im).save(file,quality=92)
 return {'path':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
# Bank tower's north-facing upper facade, rectified before placing onto the actual
# local side of the modeled tower. Remove foreground flagpole and building overlap.
bank=remove_lines(bank,[((476,0),(476,296),12),((511,260),(519,475),16)])
mask=np.zeros(bank.shape[:2],'uint8');cv2.fillPoly(mask,[np.array([(507,297),(557,296),(568,316),(554,338),(514,347)],'int32')],255);bank=cv2.inpaint(bank,mask,9,cv2.INPAINT_TELEA)
peace=remove_lines(peace,[((291,435),(289,554),8)])
u=warp(bank,[(345,159),(577,174),(588,392),(349,381)],(512,512))
e=warp(bank,[(207,245),(337,155),(345,396),(207,457)],(512,512))
# Smaller projecting bay side texture from the same photograph, above foliage.
b=warp(bank,[(413,302),(506,290),(510,444),(415,460)],(256,512))
# Peace tower's north face: each exposed masonry band separately rectified.
top=warp(peace,[(245,431),(369,462),(382,565),(243,532)],(512,384))
mid=warp(peace,[(242,581),(337,589),(335,778),(240,806)],(384,640))
# Photo is cropped before tree line; extend the same static stone/window band
# to lower unobserved floors by mirroring, not claiming direct coverage.
side=np.vstack([cv2.resize(top,(512,310)),cv2.resize(mid,(512,600)),cv2.resize(mid,(512,420))[::-1]])
# Use the actual resolved color/standing seams on the copper roof's north face.
# The degenerate upper strip is deliberately omitted; a regular texture crop
# preserves the color and texture, and the authored triangular mesh provides shape.
roof=warp(peace,[(252,254),(260,256),(347,392),(249,369)],(256,512))
roof=cv2.resize(roof,(256,256))
rows=[save('bank-east-upper-2015',e),save('bank-north-upper-2015',u),save('bank-north-bay-2015',b),save('peace-north-2015',side),save('peace-copper-2015',roof)]
print(json.dumps(rows,indent=2))
