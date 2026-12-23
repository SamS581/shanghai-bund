"""Fuse locally supported stereo ranges and explicit geographic fallbacks.
Run from repo root after dense_skyline_stereo.py. Source data not bundled."""
import json, numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter
from pathlib import Path
base=Path('data/reconstruction')
meta=json.load(open(base/'pudong-proxy.json'))
src=np.load('stereo-input/skyline-dense-stereo.npz')
d=src['radial']; c=src['confidence']; mask=src['mask']
labels=np.array(Image.open('public/panorama/pudong-proxy-labels.webp'))[:,:,0]
prior=np.array(Image.open('public/panorama/pudong-proxy-depth.webp')).astype(float)
prior=(prior[:,:,0]*256+prior[:,:,1])*2400/65535
out=prior.copy(); accepted=np.zeros_like(mask); rows=[]
for layer in meta['layers']:
 region=(labels==layer['id'])&mask
 nominal=layer['distance']
 stable=d[region&(c>.2)&(abs(d-nominal)<max(100,.23*nominal))]
 measured=float(np.median(stable)) if stable.size else nominal
 if stable.size<max(50, .20*region.sum()):measured=nominal
 # Avoid transferring false depth at repeated-window matches and occlusion edges.
 good=region&(c>.2)&(abs(d-measured)<max(60,.14*measured))
 filtered=median_filter(d,size=5)
 good &= abs(d-filtered)<max(30,.07*measured)
 # Normalized convolution preserves within-region geometry without bleeding across silhouettes.
 w=gaussian_filter(good.astype(float)*c,1.3)
 v=gaussian_filter(np.where(good,d*c,0),1.3)/np.maximum(w,1e-6)
 blend=np.clip(w/.35,0,1)
 out[region]=(measured*(1-blend)+v*blend)[region]
 accepted|=good
 rows.append({**layer,'priorDistance':nominal,'distance':measured,'directSupport':float(good.sum()/max(1,region.sum()))})
q=np.uint16(np.clip(out/2400,0,1)*65535+.5)
rgb=np.stack((q>>8,q&255,np.where(mask,np.where(accepted,255,80),0)),axis=-1).astype('uint8')
Image.fromarray(rgb).save('public/panorama/pudong-stereo-depth.webp',lossless=True)
stereo=json.load(open(base/'stereo/skyline-stereo-refined.json'))
stats=json.load(open(base/'stereo/skyline-dense-stereo-stats.json'))
output={'width':960,'height':427,'depthMax':2400,'C1':stereo['C1'],'K1':stereo['K1'],'E1':stereo['E1'],'baseline':stereo['baseline'],'heldout_median_px':stereo['heldout_median'],'directSupport':float(accepted.sum()/mask.sum()),'stereoConfidenceFraction':stats['confident_fraction'],'layers':rows,'source':'2026 April and July calibrated photographic stereo; remaining samples are regularized map/region estimates.'}
(base/'pudong-stereo-proxy.json').write_text(json.dumps(output,indent=2)+'\n')
print(output['directSupport'],[(r['name'],round(r['distance']),round(r['directSupport'],2)) for r in rows])
