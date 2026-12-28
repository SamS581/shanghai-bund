"""Reproject independently marked training stripes on the actual visible
deck profile. Report inter-view plan agreement; do not fit holdout images."""
import numpy as np,json
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'south-native-pavement-atlas-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);Q=np.load(R/'south-native-visible-deck-height-private.npz');Z=Q['height'];vis=Q['visible'];inds=distance_transform_edt(~vis,return_distances=False,return_indices=True);filled=Z[tuple(inds)];interp=RegularGridInterpolator((Q['y'],Q['x']),filled,bounds_error=False,fill_value=np.nan);cs.update({v['row']:v for v in json.load(open(R/'south-stripe-extra-camera-private.json'))});M=json.load(open(R/'south-stripe-training-visual-marks-private.json'));out=[]
for k,lines in M.items():
 i=int(k);q=cs[i];assert q['part']=='training';c=C[i][[0,2,1]]*[1,-1,1]
 for n,coords in enumerate(lines):
  pts=np.array(coords);ra=np.c_[(pts[:,0]-q['principal'][0])/q['focalPx'],(pts[:,1]-q['principal'][1])/q['focalPx'],np.ones(len(pts))]@np.asarray(q['cameraFrame']);ra=ra[:,[0,2,1]]*[1,-1,1];den=ra[:,2]-ra[:,:2]@plane[:2];num=(c[:2]-center)@plane[:2]+plane[2]-c[2];t=num/den;P=c+t[:,None]*ra
  valid=np.ones(len(pts),bool)
  for _ in range(6):
   along=(P[:,:2]-center)@F;side=(P[:,:2]-center)@U;z=interp(np.c_[side,along]);new_t=(z-c[2])/ra[:,2];valid&=np.isfinite(new_t);t=np.where(np.isfinite(new_t),new_t,t);P=c+t[:,None]*ra
  along=(P[:,:2]-center)@F;side=(P[:,:2]-center)@U;valid&=(t>0)&(t<35)&(abs(side)<5)&(along>-2)&(along<14)
  print('diagnostic',i,n,'along',np.round(along,2),'side',np.round(side,2),'valid',valid.sum(), 'depth',np.round(t,2),flush=True)
  if valid.sum()<2:continue
  A=np.c_[side[valid],np.ones(valid.sum())];slope,c0=np.linalg.lstsq(A,along[valid],rcond=None)[0];res=np.abs(A@np.array([slope,c0])-along[valid]);o=dict(row=i,sourceLine=n,count=int(valid.sum()),meanAlong=float(np.mean(along[valid])),medianAlong=float(np.median(along[valid])),fittedCenter=float(c0),slope=float(slope),medianResidual=float(np.median(res)),sideRange=float(np.ptp(side[valid])),points=np.c_[along[valid],side[valid]].tolist());out.append(o); print({k:v for k,v in o.items()if k!='points'})
(R/'south-visible-deck-stripe-track-fit-private.json').write_text(json.dumps(out,indent=2))
