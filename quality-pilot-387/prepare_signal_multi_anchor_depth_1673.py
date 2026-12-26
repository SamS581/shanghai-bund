"""Reuse exact exported model triangles with common calibrated heading,
translate camera basis for two new fitting anchors; rasterize both. No
re-export or geometry alteration. Keep per-anchor depth and source masks."""
import numpy as np,json,subprocess
from pathlib import Path
from PIL import Image
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';S=J/'signal-skyline-projection-1672';O=J/'signal-multi-anchor-skyline-1673';O.mkdir(exist_ok=True)
D=json.load(open(S/'skyline-depth-export-public.json'));basis=np.array(D['cameraBasisBlender']);c0=np.array(D['cameraWorldBlender'])
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];base=np.fromfile(S/'source65-city-camera-triangles-private.f32','<f4').reshape(-1,3,3)
exe=Path('/tmp/raster_signal_skyline_depth_1672')
for i in(60,73):
 c=np.array([C[i,0],-C[i,2],C[i,1]]);shift=(c-c0)@basis
 q=base-shift[None,None,:];q.astype('<f4').tofile(O/f'source{i}-camera-triangles-private.f32')
 subprocess.run([str(exe),str(O/f'source{i}-camera-triangles-private.f32'),str(O/f'source{i}-depth-private.f32')],check=True)
 d=np.fromfile(O/f'source{i}-depth-private.f32','<f4').reshape(1200,1800);valid=np.isfinite(d);m=np.asarray(Image.open(O/f'source{i}-skyline-alpha-private.png'))[:,:,3]>127;both=valid&m
 Image.fromarray(np.uint16(np.where(valid,np.clip(d,0,4095)*65535/4096,65535))).save(O/f'source{i}-depth-private.png')
 rep={'sourceCamera':i,'cameraWorldBlender':c.tolist(),'cameraBasisBlender':basis.tolist(),'width':1800,'height':1200,'focalPixels':1200,'depthNormalizationM':4096,'actualExportedModelTriangles':len(base),'modelDepthPixels':int(valid.sum()),'photoMaskPixels':int(m.sum()),'maskDepthOverlapPixels':int(both.sum()),'maskDepthOverlapFraction':float(both.sum()/m.sum())}
 (O/f'source{i}-depth-public.json').write_text(json.dumps(rep,indent=2));print(rep)
