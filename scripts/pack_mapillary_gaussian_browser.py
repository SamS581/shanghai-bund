"""Export the actual training model parameters for the browser, not screenshots."""
import argparse,json,gzip,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('training',type=Path);p.add_argument('public',type=Path);p.add_argument('report',type=Path);p.add_argument('--resolution',type=int,required=True);a=p.parse_args();a.public.mkdir(exist_ok=True,parents=True)
rows=[]
for tag in ('initial','optimized'):
    data=np.load(a.training/(tag+'-model.npz'));xyz=data['xyz'];axes=data['axes']*data['scale'][:,None,:];dc=data['dc'];sh=data['sh'];opacity=data['opacity']
    # 25 floats: xyz / three world-space scaled covariance axes / logit DC /
    # first-order RGB-direction coefficient matrix / opacity.
    v=np.column_stack([xyz,axes[:,:,0],axes[:,:,1],axes[:,:,2],dc,sh.reshape(len(xyz),9),opacity]).astype('<f4')
    assert v.shape[1]==25 and np.isfinite(v).all()
    payload=gzip.compress(struct.pack('<I',len(v))+v.tobytes(),compresslevel=7,mtime=0)
    parts=[]
    for i,off in enumerate(range(0,len(payload),512*1024)):
        f=a.public/(f'{tag}-part-{i:02d}.gz');f.write_bytes(payload[off:off+512*1024]);parts.append(f.name)
    rows.append({'model':tag,'count':len(v),'bytes':len(payload),'parts':parts})
r=json.load(open(a.training/'training-report.json'));a.report.write_text(json.dumps({'source':'Mapillary / andreymaznyak, CC BY-SA 4.0, trained image-derived radiance parameters','models':rows,'strideFloats':25,'trainingSteps':r['completedSteps'],'trainingResolutionScale':r['resize'],'trainingResolution':a.resolution,'kernel':r['kernel'],'limits':'Browser sorts ellipses back to front by camera depth; training used depth-sorted fragments and bounded raster kernel. West-facing sector only; no full-route claim.'},indent=2)+'\n')
