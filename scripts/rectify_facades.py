"""Rectify selected Commons facade photos into page-wide local wall textures.
Derivatives licensed CC BY-SA 4.0, from ScareCriterion12 (2017) and Legolas1024 (2020).
Coordinates are marked on Commons 500x889/960x543 previews and scaled to full image.
"""
import sys, numpy as np
from PIL import Image
from pathlib import Path
def rectify(file,preview_size,quad,outsize,dest):
 im=Image.open(file).convert('RGB');sx=im.width/preview_size[0];sy=im.height/preview_size[1]
 # PIL QUAD input order: upper-left, lower-left, lower-right, upper-right.
 quad=tuple(c for x,y in quad for c in (x*sx,y*sy))
 patch=im.transform(outsize,Image.Transform.QUAD,quad,resample=Image.Resampling.BICUBIC)
 # Mild white balance only; original shadows/details remain baked into texture.
 rgb=np.asarray(patch,dtype=np.float32)*np.array([.94,.98,1.045]);out=Image.fromarray(np.uint8(np.clip(rgb,0,255)))
 out.save(dest,'WEBP',quality=88,method=6)
rectify(sys.argv[1],(500,889),[(32,358),(22,734),(481,734),(468,358)],(896,860),'public/facades/customs-facade.webp')
rectify(sys.argv[2],(960,543),[(103,226),(90,472),(876,472),(875,226)],(1280,410),'public/facades/hsbc-facade.webp')
rectify(sys.argv[2],(960,543),[(418,158),(414,224),(546,224),(542,158)],(384,276),'public/facades/hsbc-crown.webp')
rectify(sys.argv[3],(500,666),[(201,318),(200,531),(303,531),(303,318)],(384,900),'public/facades/peace-facade.webp')
