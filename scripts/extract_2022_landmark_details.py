"""Local stone/clock/drum texture maps from CC BY-SA 4.0 2022 source photos.
No full photographic image is embedded; output derivatives retain CC BY-SA.
"""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('originals',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
I=cv2.imread(str(a.originals/'07.jpg'));h,w=I.shape[:2];clock=I[int(385/900*h):int(497/900*h),int(365/1200*w):int(445/1200*w)]
H=cv2.imread(str(a.originals/'02.jpg'));h,w=H.shape[:2]
out=[]
def save(name,img):
 f=a.out/(name+'.webp');cv2.imwrite(str(f),img,[cv2.IMWRITE_WEBP_QUALITY,95]);out.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
def warp(im,src,name,size):
 w,h=size;M=cv2.getPerspectiveTransform(np.float32(src),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]));save(name,cv2.warpPerspective(im,M,(w,h),flags=cv2.INTER_CUBIC))
warp(clock,[[63,152],[148,138],[144,246],[55,260]],'customs-clock-south-2022',(384,384))
warp(clock,[[148,138],[212,160],[210,267],[144,246]],'customs-clock-east-2022',(384,384))
# Correct photographed dial ellipticity into circular UV; physical diameter set by mesh.
for key,rect in [('south',(50,45,353,312)),('east',(94,52,336,321))]:
 name='customs-clock-'+key+'-2022';f=a.out/(name+'.webp');im=cv2.imread(str(f));x,y,x1,y1=rect
 out[:]=[q for q in out if q['file']!=f.name]
 save(name,cv2.resize(im[y:y1,x:x1],(384,384),interpolation=cv2.INTER_CUBIC))
warp(clock,[[54,282],[146,266],[137,356],[47,365]],'customs-shaft-south-2022',(384,448))
warp(clock,[[147,266],[205,287],[206,371],[142,355]],'customs-shaft-east-2022',(384,448))
# A central stone patch directly from the dome and an octagonal drum bay.
def hp(quad):return np.array(quad)*[w/1200,h/900]
warp(H,hp([[554,238],[588,237],[591,250],[550,250]]),'hsbc-dome-stone-2022',(384,256))
warp(H,hp([[544,286],[600,284],[603,341],[540,343]]),'hsbc-drum-2022',(384,384))
sources=[]
for i,title in [(2,'HSBC_Building,_Shanghai_1.jpg'),(7,'The_Bund_2.jpg')]:
 f=a.originals/f'{i:02}.jpg';sources.append(dict(url='https://commons.wikimedia.org/wiki/File:'+title,author='钉钉',license='CC BY-SA 4.0',sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
(a.out/'landmark-details-2022-manifest.json').write_text(json.dumps(dict(sources=sources,outputs=out,changes='Cropped and perspective rectified surface textures; reconstructed authored geometry. Unobserved side materials reused.'),indent=2,ensure_ascii=False)+'\n')
