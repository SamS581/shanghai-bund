"""Extract real post-2010 seawall appearance, with source data in ASSETS.md."""
from pathlib import Path
from PIL import Image
import argparse
p=argparse.ArgumentParser()
p.add_argument('day',type=Path);p.add_argument('night',type=Path)
a=p.parse_args();out=Path('public/materials');out.mkdir(exist_ok=True)
# Crop only the static face, no visitors or vessels. Vertical water staining
# and dark drain apertures are retained. The texture is a repeating sample,
# not the exact surveyed longitudinal distribution.
Image.open(a.day).convert('RGB').crop((1640,2701,1994,2784)).resize((512,128),Image.Resampling.LANCZOS).save(out/'seawall-day-2016.webp',quality=92)
import numpy as np
# Suppress nearly white transient highlights on the night wall sample while
# retaining the actual blue panels and their observed illumination gradient.
n=np.asarray(Image.open(a.night).convert('RGB').crop((3988,1478,4516,1537)).resize((512,128),Image.Resampling.LANCZOS)).astype(float)
r,g,b=n[:,:,0],n[:,:,1],n[:,:,2]; chroma=b-np.minimum(r,g)
mask=np.clip((np.minimum(r,g)-105)/70,0,1)*np.clip((110-chroma)/75,0,1)
target=np.stack([r*.36,g*.55,b],axis=2)
n=n*(1-mask[:,:,None])+target*mask[:,:,None]
Image.fromarray(np.uint8(np.clip(n,0,255))).save(out/'seawall-night-2026.webp',quality=92)
