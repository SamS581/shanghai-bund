"""Combine eight owner-private source interior tiles, with no resampling
claim beyond constant tile coordinates. Preserve 16-bit inferred height."""
from pathlib import Path
from PIL import Image
import numpy as np,json
P=Path(__file__).resolve().parent;A=P/'owner-paving-material-private';ids=['light01','light02','light03','light04','light05','light06','dark01','dark02'];w,h=256,512
for suffix,mode in [('basecolor','RGB'),('roughness','L'),('height','I;16')]:
 if mode=='I;16':atlas=np.zeros((2*h,4*w),np.uint16)
 else:atlas=Image.new(mode,(4*w,2*h))
 for i,k in enumerate(ids):
  im=Image.open(A/f'{k}-{suffix}-private.png');x=i%4*w;y=(1-i//4)*h
  if mode=='I;16':
   # Pillow resizes integer images via mode I, preserving >8-bit values.
   a=np.array(im.convert('I').resize((w,h),Image.Resampling.BILINEAR),np.uint16);atlas[y:y+h,x:x+w]=a
  else:atlas.paste(im.convert(mode).resize((w,h),Image.Resampling.BILINEAR),(x,y))
 if mode=='I;16':atlas=Image.fromarray(atlas)
 atlas.save(A/f'1737-stone-{suffix}-atlas-private.png')
json.dump({'tiles':ids,'tileResolution':[w,h],'atlasResolution':[4*w,2*h],'layout':'row zero starts lower-left Blender UV; .01 UV inset each tile; 180° deterministic slab orientation, no source-wide photo projection','limits':'Source optical interiors resized; inferred material maps, not calibrated albedo or true height.'},open(P/'stone-atlas-layout-public.json','w'),indent=2)
