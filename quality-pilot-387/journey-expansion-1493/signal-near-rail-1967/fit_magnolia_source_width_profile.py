"""Exact native extrusion and manually observed source width profiles from
training whole panoramas. Marked true outer edges without native-width overlay.
Width only; center displacement diagnostic, no map/pose fitting."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);V=np.array(json.load((P/'magnolia-native-exact-mesh-material-private.json').open())['vertices']);C={q['row']:q for q in json.load((P/'magnolia-train-cameras-private.json').open())};G=json.load((P/'magnolia-manual-train-grid-private.json').open());M=json.load((P/'magnolia-manual-train-marks-private.json').open());mapdata=json.load((P/'magnolia-public-map-native-private.json').open());center=np.array(mapdata['footprintNativeXY'])[:-1].mean(0);out=[]
def project(v,c):
 a=(v-B@np.array(c['cameraLocalM']))@np.array(c['nativeFrame']).T;return np.array(c['principal'])+c['focal']*a[...,:2]/a[...,2:]
def bounds(poly,y):
 vals=[]
 for p,q in zip(poly,np.roll(poly,-1,axis=0)):
  if min(p[1],q[1])<=y<=max(p[1],q[1])and abs(p[1]-q[1])>1e-8:vals.append(p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1]))
 return min(vals),max(vals)
for r,marks in M.items():
 c=C[int(r)];uv=project(V,c);poly=uv[ConvexHull(uv).vertices];rec=[]
 for z,ab in marks.items():
  y=next(q['y']for q in G[r]['scanlines']if q['z']==int(z));a,b=bounds(poly,y);l,h=ab;rec.append(dict(zM=int(z),scanY=y,sourceBounds=ab,nativeBounds=[a,b],sourceWidth=h-l,nativeWidth=b-a,widthRatio=(h-l)/(b-a),centerDelta=(l+h-a-b)/2))
 out.append(dict(row=int(r),records=rec));print(r,[(q['zM'],round(q['widthRatio'],3),round(q['centerDelta'],1))for q in rec])
profile=[]
for z in sorted(map(int,next(iter(M.values())).keys())):
 rec=[q for a in out for q in a['records']if q['zM']==z];ratio=np.array([q['widthRatio']for q in rec]);centerDelta=np.array([q['centerDelta']for q in rec]);profile.append(dict(zM=z,views=len(rec),medianWidthRatio=float(np.median(ratio)),widthRatioP10P90=np.percentile(ratio,[10,90]).tolist(),medianCenterDeltaPx=float(np.median(centerDelta)),centerDeltaP10P90Px=np.percentile(centerDelta,[10,90]).tolist()))
print(profile);(P/'magnolia-manual-train-width-profile-private.json').write_text(json.dumps(dict(views=out,profile=profile,limits='Direct observed upper silhouette width from upsampled original 3840px panorama. No invented higher-res appearance. Center residual separate; limited azimuth range and source pose errors prohibit unconstrained center shift. No geometry selected.'),indent=2))
