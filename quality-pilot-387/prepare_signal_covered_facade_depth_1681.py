"""Apply exact map-group transform to existing combined architecture
camera triangles, rerasterize model-depth gates after covered facade fix."""
import numpy as np,json,subprocess
from pathlib import Path
from PIL import Image
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';S=J/'signal-west-native-facade-1674';A=J/'signal-west-physical-texture-1678';O=J/'signal-covered-facade-edge-1681'
g=json.load(open(O/'covered-facade-edge-public.json'));base=g['fixedBaseY'];scale=(g['estimatedTopY']-base)/(g['oldTopY']-base);dx,dz=g['rigidHorizontalShiftXZ']
for i in(60,65,73):
 r=json.load(open(A/f'source{i}-full-west-depth-public.json'));q=np.fromfile(A/f'source{i}-full-west-triangles-private.f32','<f4').reshape(-1,3,3);assert len(q)>=23302
 c=np.array(r['cameraWorldBlender']);basis=np.array(r['cameraBasisBlender']);w=q[17893:23302].astype(float)@basis.T+c;w[:,:,0]+=dx;w[:,:,1]-=dz;w[:,:,2]=base+(w[:,:,2]-base)*scale;q[17893:23302]=(w-c)@basis
 q.astype('<f4').tofile(O/f'source{i}-revised-west-triangles-private.f32');subprocess.run(['/tmp/raster_signal_skyline_depth_1672',str(O/f'source{i}-revised-west-triangles-private.f32'),str(O/f'source{i}-revised-west-depth-private.f32')],check=True)
 d=np.fromfile(O/f'source{i}-revised-west-depth-private.f32','<f4').reshape(1200,1800);ok=np.isfinite(d);alpha=np.asarray(Image.open(S/f'source{i}-west-architecture-alpha-private.png'))[:,:,3]>127
 Image.fromarray(np.uint16(np.where(ok,np.clip(d,0,255.99)*65535/256,65535))).save(O/f'source{i}-revised-west-depth-private.png')
 r.update({'previousModelDepthPixels':r['modelDepthPixels'],'previousOverlapPixels':r['overlapPixels'],'modelDepthPixels':int(ok.sum()),'overlapPixels':int((alpha&ok).sum()),'supportedModelDepthFraction':float((alpha&ok).sum()/max(1,ok.sum())),'coveredFacadeTrianglesModified':5409});(O/f'source{i}-revised-west-depth-public.json').write_text(json.dumps(r,indent=2));print(i,r['overlapPixels'])
