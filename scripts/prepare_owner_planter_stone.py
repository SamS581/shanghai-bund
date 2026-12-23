"""Owner-authorized December 2025 cream stone from IMG_4263.
Only a small static stone crop is distributed; no original EXIF, people,
or private source URL. Coordinates are on a 1600x1200 preview, scaled
back to the full image. A narrow sample is tiled on rebuilt geometry.
"""
from pathlib import Path
import argparse
from PIL import Image,ImageOps,ImageEnhance
import pillow_heif
p=argparse.ArgumentParser();p.add_argument('photo',type=Path);a=p.parse_args();pillow_heif.register_heif_opener()
im=ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB')
# Bright unoccluded fluted near-corner pier from the central planter.
box=(331,1036,343,1155);x0,y0,x1,y1=box
crop=im.crop((round(x0*im.width/1600),round(y0*im.height/1200),round(x1*im.width/1600),round(y1*im.height/1200)))
crop=crop.resize((96,384),Image.Resampling.LANCZOS)
crop=ImageEnhance.Color(crop).enhance(.55)
crop.save('public/materials/roadside-planter-stone-owner2025.webp',quality=91)
