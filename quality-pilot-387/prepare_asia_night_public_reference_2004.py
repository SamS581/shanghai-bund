"""Reproducible crop of publicly licensed Asia Building upper façade.
Siyuwj, The Bund at night, 2019-10-17 12.jpg, CC BY-SA 4.0.
https://commons.wikimedia.org/wiki/File:The_Bund_at_night,_2019-10-17_12.jpg
The rectified derivative is CC BY-SA 4.0; do not strip this attribution."""
from PIL import Image
from pathlib import Path
import hashlib,urllib.request
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references');R.mkdir(parents=True,exist_ok=True)
p=R/'asia-2019-siyuwj.jpg'
if not p.exists():
 url='https://upload.wikimedia.org/wikipedia/commons/f/fd/The_Bund_at_night%2C_2019-10-17_12.jpg'
 req=urllib.request.Request(url,headers={'User-Agent':'ShanghaiBundVisualResearch/1.0'})
 with urllib.request.urlopen(req,timeout=60)as resp:p.write_bytes(resp.read())
assert hashlib.sha256(p.read_bytes()).hexdigest()=='adee36a8ea2f81cdf35994d5947929ce993e68d5288826c9c2faa2c3a4a709f7'
im=Image.open(p).convert('RGB');scale=im.width/1100
quad=[(188,210),(195,363),(862,363),(873,208)]
tex=im.transform((2048,470),Image.Transform.QUAD,[v*scale for pt in quad for v in pt],resample=Image.Resampling.BICUBIC)
tex.save(R/'asia-upper-night-rectified.png')
