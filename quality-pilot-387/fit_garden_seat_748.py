"""Fit a bounded low stone garden retaining/seating edge to supported
training masonry points. Inspect calibrated training projections.
No holdout image or reference colors used."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');q=p/'central-garden-747';D=np.load(q/'edge-points-private.npz');P,L,C,R=[D[k] for k in ['points','label','camera','relative']];m=json.load(open('release382/Full-scene/scene-manifest.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);B=m['westBorder']['nodes'];bz=np.array([v['zM'] for v in B]);bo=np.array([v['smoothOffsetM'] for v in B])
def ground(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for k in m['pavement']['planeBands']:
  a,b,c=k['planeYXZ'];lo,hi=k['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);t=v*v*(3-2*v);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def border(z):return np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo)
# Weight each camera equally to avoid the nearest panorama dominating.
nodes=[]
for z in np.arange(-12.5,78,5):
 s=(abs(P[:,2]-z)<3.0)&np.isin(L,[3,4])&(R[:,0]>-1.35)&(R[:,0]<.85)&(R[:,1]>.045)&(R[:,1]<.7);cams=np.unique(C[s]);n=int(s.sum())
 if len(cams)<3 or n<40:continue
 arr=np.array([np.median(R[s&(C==c)],0) for c in cams]);off=float(np.median(arr[:,0]));h=np.array([np.percentile(R[s&(C==c),1],85) for c in cams]);height=float(np.clip(np.median(h)+.025,.33,.52))
 err=np.abs(arr[:,0]-off);nodes.append(dict(z=float(z),offset=off,height=height,independentCameras=len(cams),samples=n,medianCameraResidualM=float(np.median(err))))
# Fit only the well-supported contiguous central band; avoid unsupported
# long northern extrapolation. Use short bounded interpolation over gaps.
Z=np.arange(-10,76.01,.5);a=np.array([[v['z'],v['offset'],v['height']] for v in nodes]);offset=gaussian_filter1d(np.interp(Z,a[:,0],a[:,1]),2.3); # front face slight eastward of median masonry returns
front=border(Z)+offset+.16;height=gaussian_filter1d(np.interp(Z,a[:,0],a[:,2]),2.3);g=ground(front,Z)
prof=np.c_[Z,front,g,height];width=.55
np.savez_compressed(q/'seat-profile-748-private.npz',profile=prof,width=width)
src=json.load(open(p/'central-road-718/manifest.json'))['sources'];rows=[]
for c in src:
 if c['key'] not in ['view-15','view-40','view-60','view-80']:continue
 im=Image.open(p/'central-road-718'/(c['key']+'.jpg')).convert('RGB');w,h=im.size;f=c['intrinsicsNormalized'][0];pos=np.array(c['cameraWorldM']);R0=np.array(c['rotationWorldToCamera']);draw=ImageDraw.Draw(im)
 for name,V,color in [('seat front top',np.c_[front,g+height,Z],'cyan'),('seat front foot',np.c_[front,g,Z],'orange'),('seat rear top',np.c_[front-width,g+height,Z],'yellow')]:
  Y=(V-pos)@R0.T;uv=np.c_[(.5+f*Y[:,0]/Y[:,2])*w,(.5+f*Y[:,1]/Y[:,2])*h];good=(Y[:,2]>0)&(uv[:,0]>0)&(uv[:,0]<w)&(uv[:,1]>0)&(uv[:,1]<h)
  for i in range(len(Z)-1):
   if good[i] and good[i+1]:draw.line([tuple(uv[i]),tuple(uv[i+1])],fill=color,width=3)
 im=im.crop((0,int(h*.45),w,int(h*.93)));im.thumbnail((1200,700));im.save(q/(c['key']+'-seat-overlay-private.jpg'),quality=93)
r={'fittedNodes':len(nodes),'rangeM':[float(Z[0]),float(Z[-1])],'medianCameraResidualM':float(np.median([v['medianCameraResidualM'] for v in nodes])),'heightM':[float(height.min()),float(height.max())],'widthM':width,'medianIndependentCameras':float(np.median([v['independentCameras'] for v in nodes])),'limits':'Camera-balanced masonry return profiles with local smoothing and inferred ledge width/section; not a precisely measured stone joinery survey. Actual training overlays must be inspected for any gross errors.'};(q/'seat-fit-748-public.json').write_text(json.dumps(r,indent=2));(q/'seat-fit-748-private.json').write_text(json.dumps(nodes,indent=2));print(r)
