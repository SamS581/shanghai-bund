"""Soramimi 2015 CC BY-SA 4.0 vegetation/curb detail from photo 005:
https://commons.wikimedia.org/wiki/File:The_Bund_20150914-10.jpg
Manual sky/person-free material sample, exposure normalized. No original photo
or identifiable person included. All derived assets retain CC BY-SA 4.0.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
im=Image.open(a.source).convert('RGB');w,h=im.size;img=np.asarray(im)
def warp(q,sz):
 q=np.float32([[x*w/1100,(y+520)*h/825] for x,y in q]);W,H=sz;M=cv2.getPerspectiveTransform(q,np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]));return cv2.warpPerspective(img,M,sz,flags=cv2.INTER_CUBIC)
rows=[]
for name,q,sz,target in [
 ('planter-stone-2015',[(400,165),(488,192),(488,247),(400,219)],(384,256),122),
 ('planter-leaves-2015',[(665,70),(736,72),(739,130),(664,132)],(384,384),77),
 ('planter-grass-2015',[(868,211),(947,227),(933,257),(850,238)],(256,256),92)
]:
 color=warp(q,sz);f=color.astype('float32');gain=np.clip(target/np.mean(f),.9,1.65);color=np.uint8(np.clip(f*gain,0,255))
 file=a.out/(name+'.webp');Image.fromarray(color).save(file,quality=91);rows.append({'path':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
print(json.dumps({'source':'https://commons.wikimedia.org/wiki/File:The_Bund_20150914-10.jpg','source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest(),'author':'Soramimi','license':'CC BY-SA 4.0','changes':'Cropped and rectified photographed stone, leaves and grass; normalized exposure. No people included. Repeated surfaces of modeled 3D planter.','outputs':rows},indent=2))
