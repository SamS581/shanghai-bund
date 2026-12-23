"""Compose a leaf-card from Tree Small 02 diffuse/alpha atlases and crop bark.
Run: python scripts/prepare_tree_cards.py leaves_diff.png leaves_alpha.png bark.jpg
Requires Pillow. Source file URLs and MD5s: public/materials/tree-manifest.json.
"""
import sys,math,random
from PIL import Image,ImageDraw
random.seed(42)
src=Image.open(sys.argv[1]).convert('RGB');alpha=Image.open(sys.argv[2]).convert('L')
src.thumbnail((512,512),Image.Resampling.LANCZOS);alpha=alpha.resize(src.size,Image.Resampling.LANCZOS);src.putalpha(alpha)
# Match the compressed source intermediate used in the prototype.
from io import BytesIO
tmp=BytesIO();src.save(tmp,'WEBP',quality=85,method=6);tmp.seek(0)
leaf=Image.open(tmp).convert('RGBA').crop((27,21,103,72));pix=leaf.load()
for y in range(leaf.height):
 for x in range(leaf.width):
  r,g,b,a=pix[x,y];valid=g>r*.96 and g>b*1.08 and g<170;pix[x,y]=(r,g,b,a if valid else 0)
card=Image.new('RGBA',(512,512));d=ImageDraw.Draw(card);d.line([(256,496),(252,280),(272,42)],fill=(97,103,55,255),width=5)
for i in range(48):
 t=(i+.5)/48;cy=480-t*440;radius=math.sin(t*3.14159)**.65*200;cx=256+random.uniform(-radius,radius)
 d.line([(256,cy+20),(cx,cy)],fill=(72,90,44,200),width=2)
 l=leaf.resize((random.randint(65,108),random.randint(44,72)),Image.Resampling.LANCZOS).rotate(random.uniform(-80,80),resample=Image.Resampling.BICUBIC,expand=True)
 card.alpha_composite(l,(int(cx-l.width/2),int(cy-l.height/2)))
card.save('public/materials/tree_leaf_card.webp','WEBP',quality=88,method=6)
b=Image.open(sys.argv[3]).convert('RGB');b.thumbnail((512,512),Image.Resampling.LANCZOS)
tmp=BytesIO();b.save(tmp,'WEBP',quality=82,method=6);tmp.seek(0)
Image.open(tmp).crop((25,230,122,475)).resize((256,512),Image.Resampling.LANCZOS).save('public/materials/tree_bark.webp','WEBP',quality=85,method=6)
