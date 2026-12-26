"""Limit the semantic visual hull to independently recovered cross-supported
vegetation stereo samples. Unbounded visual-cone intersections are rejected."""
import numpy as np,json
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
from pathlib import Path
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-mature-roadside-canopies-1675';a=np.load(J/'west-full-static-stereo-1586/west-stereo-1586-private.npz');x=a['xyz'];m=(a['label']==8)&(x[:,0]>70)&(x[:,0]<190)&(x[:,1]>-.5)&(x[:,1]<22)&(x[:,2]>480)&(x[:,2]<635);q=x[m];qc=a['rgb'][m]
v=np.load(O/'mature-crown-hull-private.npz');p=v['V'];d,ix=cKDTree(q).query(p)
# Bound inferred canopy volumes to measured surface neighborhoods.
# Require 3-photo support before fill; explicitly keep only mature
# roadside strip, not the young plaza plantings or open road.
test=(d<=2.5)&(v['support']>=3)&(p[:,1]>1.8)&(p[:,0]<178)
p0=p[test];colors=v['RGB'][test]*.60+255*qc[ix[test]]*.40
np.savez_compressed(O/'mature-crown-stereo-constrained-private.npz',V=p0,RGB=colors,support=v['support'][test],measurementDistanceM=d[test],pitch=v['pitch'])
r=json.load(open(O/'mature-crown-hull-public.json'));r.update({'actualCrossSupportedVegetationStereoPointsInVolume':int(len(q)),'retainedNearStereoCrownVoxels':int(test.sum()),'rejectedFromBroadVisualHull':int(len(p)-test.sum()),'medianDistanceToMeasuredVegetationM':float(np.median(d[test])),'maxDistanceToMeasuredVegetationM':float(d[test].max()),'retainedBoundsXYZ':[p0.min(0).tolist(),p0.max(0).tolist()],'constrainedLimits':'Visual hull points constrained within 2.5m of actual stereo surfaces, not measured full-volume occupancy. Mature canopy foliage is inferred; source colors estimated from calibrated photos and actual stereo points.'});(O/'mature-crown-stereo-constrained-public.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='componentBounds'})
# Project accepted hull diagnostic to source reference.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);rr=np.cross(f,[0,1,0]);rr/=np.linalg.norm(rr);u=np.cross(rr,f)
for i in(65,62):
 im=Image.open(J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(im);qq=p0-C[i];de=qq@f;px=449.5+600*(qq@rr)/de;py=299.5-600*(qq@u)/de
 for uu,vv in zip(px[::2],py[::2]):
  if 0<=uu<900 and 0<=vv<600:dr.point((float(uu),float(vv)),fill=(233,255,65))
 im.save(O/f'source{i}-stereo-constrained-hull-private.jpg',quality=93)
