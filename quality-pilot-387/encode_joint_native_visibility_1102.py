"""Encode native 1101 corrected raster using actual 1093 scene object IDs.
Radial depth 16-bit (0–3500m), object pass identity 16-bit. No heldout inputs."""
import numpy as np,json
from pathlib import Path
from PIL import Image
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'joint-bank-1091/native-projector-1101';V=[q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'];G=json.load(open(p/'actual-north-context-1029-private.json'));I=json.load(open(p/'joint-bank-1091/actual-pass-indices-1100-private.json'));ids=np.array([I.get(q['object'],0) for q in G],dtype='i4');assert ids.max()<65536;manifest=[]
for q in V:
 D=np.load(d/(q['name']+'-1101-visibility-private.npz'));j=D['ids'];z=D['radial'];valid=(j>=0)&np.isfinite(z)&(z>0)&(z<3500);ID=np.where(valid,ids[np.maximum(j,0)],0);dep=np.uint16(np.clip(np.where(valid,np.round(z/3500*65535),0),0,65535));H,W=q['shape'];a=np.zeros((H,W,3),dtype='u1');b=a.copy();a[...,0]=dep>>8;a[...,1]=dep&255;b[...,0]=ID>>8;b[...,1]=ID&255;depth=d/(q['name']+'-1102-depth.png');ident=d/(q['name']+'-1102-id.png');Image.fromarray(a).save(depth);Image.fromarray(b).save(ident)
 manifest.append({'cameraWorldM':q['C'],'rotationWorldToCamera':q['R'],'intrinsicsNormalized':[q['F']/W,q['F']/H,.5,.5],'sourceFile':str(d/(q['name']+'-1101-rgba-private.png')),'visibilityTexture':str(depth),'idTexture':str(ident)})
(d/'source-manifest-1102-private.json').write_text(json.dumps(manifest,indent=2));print(len(manifest),int(ids.max()))
