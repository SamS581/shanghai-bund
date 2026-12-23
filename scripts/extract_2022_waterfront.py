"""Rectify small CC BY-SA 4.0 photo-derived materials for actual 2022 landmarks.
Input originals: 01.jpg Gutzlaff Signal Tower & The Bund; 07.jpg The Bund 2,
by Wikimedia user 钉钉. All output textures are modified CC BY-SA 4.0.
"""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
tower=cv2.imread(str(a.source/'01.jpg'));bench=cv2.imread(str(a.source/'07.jpg'))
# Coordinates in the displayed crop of original photograph, not generated source.
tower=tower[int(tower.shape[0]*.27):,int(tower.shape[1]*.04):int(tower.shape[1]*.22)]
bench=bench[int(bench.shape[0]*.76):int(bench.shape[0]*.96),:int(bench.shape[1]*.42)]
out=[]
def warp(im,src,name,size):
 w,h=size;M=cv2.getPerspectiveTransform(np.float32(src),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]));img=cv2.warpPerspective(im,M,(w,h),flags=cv2.INTER_CUBIC)
 fn=a.dest/(name+'.webp');cv2.imwrite(str(fn),img,[cv2.IMWRITE_WEBP_QUALITY,91]);out.append(dict(file=fn.name,sha256=hashlib.sha256(fn.read_bytes()).hexdigest()))
warp(tower,[[327,1470],[390,1468],[387,1631],[320,1634]],'gutzlaff-brick-upper',(512,384))
warp(tower,[[558,560],[599,560],[579,700],[538,700]],'gutzlaff-shaft-stone',(256,512))
warp(bench,[[131,283],[497,230],[496,249],[133,308]],'bund-bench-wood-2022',(512,96))
warp(bench,[[102,335],[281,305],[280,358],[100,394]],'bund-bench-stone-2022',(384,128))
warp(bench,[[40,155],[554,105],[554,174],[34,236]],'bund-hedge-2022',(512,128))
src=[]
for i,title in [(1,'Gutzlaff_Signal_Tower_%26_The_Bund.jpg'),(7,'The_Bund_2.jpg')]:
 f=a.source/f'{i:02}.jpg';src.append(dict(url='https://commons.wikimedia.org/wiki/File:'+title,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),author='钉钉',license='CC BY-SA 4.0'))
(a.dest/'waterfront-2022-manifest.json').write_text(json.dumps(dict(sources=src,outputs=out,changes='Cropped, perspective rectified, repeated texture surfaces; independently authored geometry.'),indent=2,ensure_ascii=False)+'\n')
