"""Window-constrained piecewise source texture mapping within fixed physical
facade quads. Bounding marks exclude the neighboring building and sky.
Only source image color is warped; no change to physical mesh geometry.
"""
from pathlib import Path
import cv2,numpy as np,json
from scipy.spatial import Delaunay
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
source=cv2.imread(str(R/'hotel-night-2019-hotel-crop.jpg'));night=json.load(open(R/'hotel-night-2019-window-matches-private.json'));day=json.load(open(R/'hotel-2013-day-window-matches-private.json'));scale=np.array([source.shape[1]/437,source.shape[0]/620]);out={}
quads={'9-10':[[69,330],[152,330],[152,125],[68,132]],'10-11':[[152,330],[210,330],[209,125],[152,125]],'11-0':[[210,330],[402,331],[400,134],[209,125]]}
for f,p in quads.items():
 d=day[f];a=np.array(d['dayCropXY'],np.float32)/.3+[400,800];b=np.array(night[f]['nightGridXY'],np.float32)*scale;fit=np.array(night[f]['fit'],bool)
 q=np.load(R/f'hotel-2013-day-{f}-registration-private.npz');uv=cv2.perspectiveTransform(a.reshape(-1,1,2).astype(np.float32),q['atlasTransform']).reshape(-1,2);h,w=cv2.imread(str(R/f'hotel-2013-day-{f}-reference-private.png')).shape[:2];U=uv/[w-1,h-1];B=b/source.shape[:2][::-1]
 corner=np.array([[0,1],[1,1],[1,0],[0,0]],float);c=np.array(p)*scale/source.shape[:2][::-1];ok=fit&np.all((U>.025)&(U<.975),axis=1)
 # Enforce corner order and use bordering facade rather than extrapolate
 # into roof/neighboring street. Each training window stays a hard anchor.
 X=np.r_[corner,U[ok]];Y=np.r_[c,B[ok]]
 def mapper(x):
  tri=Delaunay(X);ix=tri.find_simplex(x,tol=1e-7);result=np.zeros((len(x),2));valid=ix>=0
  t=tri.transform[ix[valid],:2];d=x[valid]-tri.transform[ix[valid],2];bc=np.einsum('nij,nj->ni',t,d);bc=np.c_[bc,1-bc.sum(1)];result[valid]=np.einsum('ni,nij->nj',bc,Y[tri.simplices[ix[valid]]]);return result,valid,tri
 xy=np.stack(np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h)),2).reshape(-1,2);v,valid,tri=mapper(xy);rat=[]
 for ii in tri.simplices:
  aa=X[ii];bb=Y[ii];rat.append(np.linalg.det((bb[1:]-bb[0]).T)/np.linalg.det((aa[1:]-aa[0]).T))
 # If a triangle would fold, do not sample it. Preserve existing physical mesh.
 bad=np.array(rat)<=1e-5;ids=tri.find_simplex(xy,tol=1e-7);valid&=~bad[np.maximum(ids,0)]
 v*=source.shape[:2][::-1];mapped=cv2.remap(source,v[:,0].reshape(h,w).astype(np.float32),v[:,1].reshape(h,w).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 alpha=valid.reshape(h,w).astype(np.uint8)*255;img=np.dstack([mapped,alpha]);cv2.imwrite(str(R/f'hotel-2019-night-{f}-bounded-reference-private.png'),img)
 pr,prvalid,_=mapper(U);pr*=source.shape[:2][::-1];err=np.linalg.norm(pr-b,axis=1);test=~fit&prvalid
 out[f]={'trainingWindowAnchors':int(ok.sum()),'reservedInside':int(test.sum()),'medianReservedPxAtCrop':float(np.median(err[test])) if test.any()else None,'foldedTrianglesExcluded':int(bad.sum()),'alphaCoverage':float(valid.mean()),'atlasDimensions':[w,h]};print(f,out[f],np.round(err[test],1))
(R/'hotel-2019-night-bounded-public.json').write_text(json.dumps({'source':'David Zhang, Bund, Shanghai night panorama, 2019; CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/; https://commons.wikimedia.org/wiki/File:Bund,_Shanghai_night_panorama.jpg','method':'Piecewise affine window-anchored and manually bounded image rectification on real corrected 3D planes; no 3D warping or photometric measurement. Folded triangles masked. Historic actual light colors, not present-day validation.','faces':out},indent=2))
