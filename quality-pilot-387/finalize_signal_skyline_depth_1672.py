"""Package perspective-correct model raster depth with 16-bit 4096 m range.
Depth and source pixels stay private; report only aggregate overlap."""
import numpy as np,json
from PIL import Image
from pathlib import Path
O=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493'/'signal-skyline-projection-1672';d=np.fromfile(O/'source65-city-depth-private.f32','<f4').reshape(1200,1800);a=np.array(Image.open(O/'source65-skyline-alpha-private.png'));v=np.isfinite(d);q=a[:,:,3]>127;both=v&q
out=np.uint16(np.where(v,np.clip(d,0,4095)*65535/4096,65535));Image.fromarray(out).save(O/'source65-city-depth-private.png')
im=a[:,:,:3].copy();im[~q]=np.uint8(im[~q]*.20);im[q&~v]=[160,38,45];Image.fromarray(im).resize((900,600)).save(O/'source65-depth-coverage-private.jpg',quality=94)
r=json.load(open(O/'skyline-depth-export-public.json'));r.update({'modelDepthPixels':int(v.sum()),'photoMaskPixels':int(q.sum()),'depthMaskOverlapPixels':int(both.sum()),'photoMaskOverlapFraction':float(both.sum()/q.sum()),'depthNormalizationM':4096});(O/'skyline-depth-export-public.json').write_text(json.dumps(r,indent=2))
