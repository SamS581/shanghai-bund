"""Connected hotel shape from actual shaft vertical edges plus independently
triangulated cornice top and roof overhang corners. Rear roof shape and
unobserved story heights inferred; no independent photo texture stretch."""
from pathlib import Path
import numpy as np,json
from scipy.spatial import Delaunay,ConvexHull
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(O/'hotel-connected-warp-hotel-physical-private.npz');v0=q['oldVertices'];v=q['newVertices'];old=np.array(json.load(open(O/'hotel-architecture-corner-fit-private.json'))['priorCornersXZ']);roof=np.array(json.load(open(O/'hotel-roof-corners-private.json'))['fittedRoofCornersMap']);top=np.array(json.load(open(O/'hotel-cornice-top-corners-private.json'))['fittedCorniceCornersMap']);H=json.load(open(O/'hotel-architecture-shaft-height-public.json'))
oldXZ=v0[:,[0,1]]*[1,-1];newXZ=v[:,[0,1]]*[1,-1];Y=v0[:,2];mask=Y>73.4;ids=np.where(mask)[0];a=np.array([newXZ[ids[np.argmin(np.linalg.norm(oldXZ[mask]-k,axis=1))]]for k in old]);b=roof[:,[0,2]]
# Upper-roof horizontal transform anchored by independently triangulated
# four visible eave corners; unobserved rear corners follow similarity.
m=a.mean(0);n=b.mean(0);U,S,V=np.linalg.svd((a-m).T@(b-n));R=U@V;scale=S.sum()/np.sum((a-m)**2);T=R*scale;offset=n-m@T
hull=newXZ[mask][ConvexHull(newXZ[mask]).vertices];A=list(a);B=list(b)
for x in hull:
 if min(np.linalg.norm(a-x,axis=1))<.10:continue
 A.append(x);B.append(x@T+offset)
A=np.array(A);B=np.array(B);tri=Delaunay(A);rat=[]
for j in tri.simplices:
 aa=A[j];bb=B[j];ratio=np.linalg.det((bb[1:]-bb[0]).T)/np.linalg.det((aa[1:]-aa[0]).T);rat.append(float(ratio))
print('roof triangle ratios',rat,'similarity scale',scale);assert min(rat)>.10
def warp(p):
 idx=tri.find_simplex(p,tol=1e-7);out=p@T+offset;ok=idx>=0
 transform=tri.transform[idx[ok],:2];d=p[ok]-tri.transform[idx[ok],2];bc=np.einsum('nij,nj->ni',transform,d);bc=np.c_[bc,1-bc.sum(1)];out[ok]=np.einsum('ni,nij->nj',bc,B[tri.simplices[idx[ok]]]);return out
base=float(Y.min());cornice=float(np.median(top[:,1]));topY=float(np.median(roof[:,1]));lower=float(H['heightMedianM']);ys=np.array([base,60.69,64.81,73.441612]);newY=np.array([base,lower,cornice,topY]);assert np.all(np.diff(newY)>0)
rep={}
for f in sorted(O.glob('hotel-connected-warp-*-private.npz')):
 key=f.name.split('hotel-connected-warp-')[1].split('-private')[0];data=np.load(f);p=data['newVertices'];y0=data['oldVertices'][:,2];xz=p[:,[0,1]]*[1,-1]
 # Additional change above the shaft cornice blends into the exact roof
 # contour; lower measured shaft corner geometry stays unchanged.
 t=np.clip((y0-64.81)/(73.441612-64.81),0,1);t=t*t*(3-2*t);d=warp(xz)-xz;xz2=xz+t[:,None]*d
 z=p.copy();z[:,0]=xz2[:,0];z[:,1]=-xz2[:,1];z[:,2]=np.interp(y0,ys,newY)
 np.savez_compressed(O/f'hotel-roof-anchored-{key}-private.npz',oldVertices=data['oldVertices'],horizontalVertices=p,newVertices=z)
 rep[key]={'vertices':len(z),'newHeightRangeM':[float(z[:,2].min()),float(z[:,2].max())],'maximumAdditionalUpperXZShiftM':float(np.max(np.linalg.norm(xz2-xz,axis=1)))}
(O/'hotel-roof-anchored-geometry-public.json').write_text(json.dumps({'limits':'Source-constrained shaft XZ, directly triangulated actual projecting cornice and roof eave heights/corners. Roof rear shape and within-story heights inferred, vertical base untouched.','oldHeightKnotsM':ys.tolist(),'newHeightKnotsM':newY.tolist(),'roofAffineAreaRatios':rat,'roofRearSimilarityScale':float(scale),'meshes':rep},indent=2));print(newY,rep['hotel-physical'])
