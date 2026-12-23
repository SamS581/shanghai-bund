"""Reduce the CC0 Radiance HDRI to a 256x128 linear environment plus sky backdrop.
Requires NumPy/Pillow. Source and original checksum in docs/ASSETS.md.
"""
import sys, numpy as np, math
from PIL import Image
from pathlib import Path
def decode(path):
 f=open(path,'rb')
 while f.readline().strip(): pass
 _,h,_,w=f.readline().decode().split();h,w=int(h),int(w)
 rgbe=np.empty((h,w,4),np.uint8)
 for y in range(h):
  a,b,c,d=f.read(4);assert a==b==2 and (c<<8|d)==w
  for ch in range(4):
   k=0
   while k<w:
    n=f.read(1)[0]
    if n>128:
     n-=128;v=f.read(1)[0];rgbe[y,k:k+n,ch]=v
    else:rgbe[y,k:k+n,ch]=np.frombuffer(f.read(n),np.uint8)
    k+=n
 rgb=rgbe[:,:,:3].astype('float32')*np.exp2(rgbe[:,:,3:4].astype('float32')-136)
 return rgb
def encode(rgb,path):
 h,w,_=rgb.shape;v=rgb.max(axis=2);mant,exponent=np.frexp(v);scale=np.where(v>1e-32,mant*256/np.maximum(v,1e-32),0)
 a=np.zeros((h,w,4),np.uint8);a[:,:,:3]=np.clip(rgb*scale[:,:,None],0,255).astype('uint8');a[:,:,3]=np.where(v>1e-32,exponent+128,0)
 with open(path,'wb') as f:
  f.write(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n'.encode())
  for row in a:
   f.write(bytes((2,2,w>>8,w&255)))
   for c in range(4):
    for j in range(0,w,128):
     v=row[j:j+128,c].tobytes();f.write(bytes((len(v),)));f.write(v)
rgb=decode(sys.argv[1]);m=np.median(rgb[:rgb.shape[0]//2])
print('source median linear radiance',m,'max',np.max(rgb));rgb=rgb/max(float(m),1e-6)*.55
small=rgb.reshape(128,4,256,4,3).mean(axis=(1,3))
Path('public/sky').mkdir(parents=True,exist_ok=True);encode(small,'public/sky/overcast.hdr')
# A separate modest-resolution photographed sky backdrop; gamma encode after soft tone map.
ldr=np.clip(rgb/(rgb+.35),0,1)**(1/2.2)
Image.fromarray(np.uint8(ldr*255)).save('public/sky/overcast.webp','WEBP',quality=87,method=6)
