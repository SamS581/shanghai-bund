"""Extract a small static unoccluded cream post sample from the licensed 2017
road survey, not the full planter photograph; geometry is rebuilt in 3D."""
from PIL import Image,ImageOps
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('photo',type=Path);a=p.parse_args()
im=Image.open(a.photo).convert('RGB')
# Coordinates in 800x600 annotated source view (frame 51).
x0,y0,x1,y1=310,519,317,552
box=tuple(round(v*s) for v,s in zip([x0,y0,x1,y1],[im.width/800,im.height/600,im.width/800,im.height/600]))
tex=im.crop(box).resize((64,192),Image.Resampling.LANCZOS)
# Match physical cream stone under diffuse daylight rather than retain
# the camera's shadow exposure. This is illustrative color normalization.
tex=ImageOps.autocontrast(tex,cutoff=2)
tex=Image.blend(tex,Image.new('RGB',tex.size,(165,151,121)),.68)
tex.save('public/materials/roadside-planter-stone-2017.webp',quality=88)
