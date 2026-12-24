"""Rectified foliage material from manually verified static regions of
training-only 1536px western photographic textures; no people/bench images.
Mirror the selected rectangles to guarantee repeating boundary continuity.
"""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
import numpy as np
out=Path('hedge-verified');out.mkdir(exist_ok=True)
meta=json.load(open('west-surfaces-v2/west-photo-manifest.json'));poses={v['id']:v for v in json.load(open('capture/poses.json'))['poses']}
r=[('face','1556278626649219',(525,962,775,990)),('top','1556278626649219',(755,920,970,941)),('face2','1395148252532445',(292,953,650,970))]
sheet=Image.new('RGB',(800,210*len(r)),(235,235,235));d=ImageDraw.Draw(sheet);rows=[]
for i,(name,id,box) in enumerate(r):
 assert poses[id]['role']=='train'
 rgba=Image.open('west-surfaces-v2/west-'+id+'.webp').convert('RGBA').crop(box);a=np.array(rgba)[:,:,3];print(name,'valid',float((a>220).mean()));assert (a>220).mean()>.93
 im=rgba.convert('RGB');# preserve physical source detail, approximate textile repetition only
 base=im.resize((256,96),Image.Resampling.LANCZOS);tile=Image.new('RGB',(512,192));tile.paste(base);tile.paste(ImageOps.mirror(base),(256,0));tile.paste(ImageOps.flip(base),(0,96));tile.paste(ImageOps.flip(ImageOps.mirror(base)),(256,96));tile.save(out/('hedge-'+name+'.webp'),quality=94)
 sheet.paste(im.resize((750,165),Image.Resampling.NEAREST),(10,210*i));d.text((10,210*i+175),id+' '+name+' '+str(box),fill='black')
 rows.append({'role':name,'sourceId':id,'nativeRectXYXY':box,'file':'hedge-'+name+'.webp','validAlphaFraction':float((a>220).mean())})
sheet.save('hedge-verified-contact.jpg',quality=92)
json.dump({'source':'andreymaznyak / Mapillary CC BY-SA 4.0; training-only Western perspective texture crop','materialSamples':rows,'limits':'Repeated photographic material; physical hedge backing profile is fitted from stereo but individual leaves and exact shape are not measured.'},open(out/'manifest.json','w'),indent=2)
