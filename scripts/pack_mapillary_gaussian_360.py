"""Losslessly export one shared trained Gaussian field, no source photos."""
import argparse,gzip,json,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('public',type=Path);p.add_argument('report',type=Path);p.add_argument('--resolution',type=int,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--kernel',type=int,default=4);p.add_argument('--fov',type=float,default=88);p.add_argument('--asset-prefix',default='mapillaryGaussian360/');p.add_argument('--depth-mask-max',type=float,default=2800);a=p.parse_args()
a.public.mkdir(exist_ok=True,parents=True);d=np.load(a.model);xyz=d['xyz'];axes=d['axes']*d['scale'][:,None,:];names=['xyz','axes','scale','opacity','dc','sh'];assert all(np.isfinite(d[k]).all() for k in names)
v=np.column_stack([xyz,axes[:,:,0],axes[:,:,1],axes[:,:,2],d['dc'],d['sh'].reshape(len(xyz),9),d['opacity']]).astype('<f4');assert v.shape[1]==25
stride=25
if 'kernelScaleRelative' in d.files:
 k=d['kernelScaleRelative'];assert k.shape==(len(xyz),) and np.all((k>0)&(k<=1));v=np.column_stack([v,k]).astype('<f4');stride=26
payload=gzip.compress(struct.pack('<I',len(v))+v.tobytes(),compresslevel=7,mtime=0)
for old in a.public.glob('shared-part-*.gz'):old.unlink()
parts=[]
for i,off in enumerate(range(0,len(payload),512*1024)):
 f=a.public/f'shared-part-{i:02d}.gz';f.write_bytes(payload[off:off+512*1024]);parts.append(f.name)
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; derived geographic radiance field','model':{'count':len(v),'bytes':len(payload),'parts':parts},'strideFloats':stride,'indexedTexture':stride==26,'cpuCull':stride==26,'trainingSteps':a.steps,'trainingResolution':a.resolution,'trainingResolutionScale':1,'kernel':a.kernel,'trainingFovDeg':a.fov,'assetPrefix':a.asset_prefix,'depthMaskMax':a.depth_mask_max,'limits':'Shared trained east skyline field from long-baseline stereo; no original photos or provider resource bytes. No complete scene claim.' if a.fov<80 else 'Single shared 3D field across four headings; no original photos or provider resource bytes in this asset. No complete scene claim.'}
a.report.write_text(json.dumps(report,indent=2)+'\n');assert len(gzip.decompress(b''.join((a.public/f).read_bytes() for f in parts)))==4+len(v)*stride*4;print(report)
