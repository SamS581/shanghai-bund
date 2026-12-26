"""Rasterize updated exact near façade depth without reloading full scene.
Original export preserved every triangle and polygon order; apply the
same rigid translation and base-anchored height transform to the 11,319
Jin Yan triangles, then perspective-correct rasterize all three anchors."""
import numpy as np,json,subprocess
from pathlib import Path
from PIL import Image
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';S=J/'signal-west-native-facade-1674';O=J/'signal-west-physical-texture-1678';O.mkdir(exist_ok=True)
g=json.load(open(J/'signal-jinyan-roof-correspondence-1677/jinyan-roof-correspondence-public.json'));base=g['fixedBaseY'];scale=(g['newCorniceY']-base)/(g['oldCorniceY']-base);dx,dz=g['rigidHorizontalShiftXZ']
for i in (65,60,73):
 r=json.load(open(S/f'source{i}-west-depth-export-public.json'));q=np.fromfile(S/f'source{i}-west-triangles-private.f32','<f4').reshape(-1,3,3);assert len(q)==23302
 c=np.array(r['cameraWorldBlender']);basis=np.array(r['cameraBasisBlender']);world=q[6574:6574+11319].astype(float)@basis.T+c
 world[:,:,0]+=dx;world[:,:,1]-=dz;world[:,:,2]=base+(world[:,:,2]-base)*scale;q[6574:6574+11319]=(world-c)@basis
 q.astype('<f4').tofile(O/f'source{i}-corrected-west-triangles-private.f32')
 subprocess.run(['/tmp/raster_signal_skyline_depth_1672',str(O/f'source{i}-corrected-west-triangles-private.f32'),str(O/f'source{i}-corrected-west-depth-private.f32')],check=True)
 d=np.fromfile(O/f'source{i}-corrected-west-depth-private.f32','<f4').reshape(1200,1800);ok=np.isfinite(d);alpha=np.asarray(Image.open(S/f'source{i}-west-architecture-alpha-private.png'))[:,:,3]>127
 Image.fromarray(np.uint16(np.where(ok,np.clip(d,0,255.99)*65535/256,65535))).save(O/f'source{i}-corrected-west-depth-private.png')
 prev=r['supportedModelDepthFraction'];r.update({'originalModelDepthPixels':r['modelDepthPixels'],'originalSupportedModelDepthFraction':prev,'modelDepthPixels':int(ok.sum()),'overlapPixels':int((alpha&ok).sum()),'supportedModelDepthFraction':float((alpha&ok).sum()/max(1,ok.sum())),'geometryCorrectionApplied':True,'modifiedTriangles':11319})
 (O/f'source{i}-corrected-west-depth-public.json').write_text(json.dumps(r,indent=2));print(i,prev,r['supportedModelDepthFraction'],r['overlapPixels'])
