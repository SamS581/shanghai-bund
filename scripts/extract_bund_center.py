"""Soramimi's 2015 CC BY-SA 4.0 panorama supplies an actual repeated
Bund Center upper-shaft material; the lotus geometry is independently modeled.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
im=Image.open(a.original).convert('RGB');w,h=im.size
crop=np.asarray(im.crop((int(w*610/1100),int(h*200/825),int(w*730/1100),int(h*450/825))))
M=cv2.getPerspectiveTransform(np.float32([(101,282),(183,279),(182,369),(99,371)]),np.float32([[0,0],[255,0],[255,255],[0,255]]))
tex=cv2.warpPerspective(crop,M,(256,256),flags=cv2.INTER_CUBIC)
gain=np.clip(120/np.median(tex),.9,1.25);tex=np.uint8(np.clip(tex.astype('float32')*gain,0,255))
Image.fromarray(tex).save(a.output,quality=94)
print(json.dumps({'source':'https://commons.wikimedia.org/wiki/File:Huangpujiang_River_and_the_Bund_2.jpg','original_sha256':hashlib.sha256(a.original.read_bytes()).hexdigest(),'derived_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'author':'Soramimi','license':'CC BY-SA 4.0','changes':'Cropped/rectified upper shaft masonry and glazing, normalized exposure. Repeated as a real material; no photograph billboard.'},indent=2))
