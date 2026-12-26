"""Rasterize nearest physical model depth for the four calibrated anchors.
Use existing deterministic C++ perspective rasterizer, 1024 m normalization.
"""
import numpy as np,json,subprocess
from pathlib import Path
from PIL import Image
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-landmark-photographic-1687';exe=Path('/tmp/raster_signal_skyline_depth_1672')
if not exe.exists():subprocess.run(['g++','-O3','-std=c++17',str(J.parent/'raster_signal_skyline_depth_1672.cpp'),'-o',str(exe)],check=True)
r=json.load(open(O/'landmark-export-public.json'));rows=[]
for i in (63,65,67,69):
 a=O/f'source{i}-landmark-depth-private.f32';subprocess.run([str(exe),str(O/f'source{i}-landmark-triangles-private.f32'),str(a)],check=True)
 d=np.fromfile(a,'<f4').reshape(1200,1800);ok=np.isfinite(d);mask=np.asarray(Image.open(O/f'source{i}-landmark-mask-private.png'))
 Image.fromarray(np.uint16(np.where(ok,np.clip(d,0,1023.99)*65535/1024,65535))).save(O/f'source{i}-landmark-depth-private.png')
 rows.append({'camera':i,'modelDepthPixels':int(ok.sum()),'semanticMaskOverlap':[int(((mask[:,:,k]>127)&ok).sum())for k in range(3)]})
(O/'landmark-depth-public.json').write_text(json.dumps({'normalizationM':1024,'views':rows,'limits':'Axial nearest modeled depth is not independent measured scene depth. Gate prevents using mismatched modeled layers and samples outside conservative per-building mask.'},indent=2));print(rows)
