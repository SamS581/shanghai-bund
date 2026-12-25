"""Prepare a static multi-anchor mesh candidate, not view-dependent swaps.
Central source surface retained; secondary surfaces admitted only where
cross-anchor-supported and not redundant with already included frontal
geometry. Derived UV coverage prevents cutting old solid fallback where
there is no new surface. Actual render evaluation still required."""
import numpy as np,json,math,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'skyline-multi-static-516';out.mkdir(exist_ok=True);order=['center','south','north'];accepted=[];rows=[]
def project(P,R,W,H):
 C=np.asarray(R['sourceCameraWorldM']);f=W/(2*math.tan(math.radians(95)/2));d=P-C
 X=np.int32(np.round((d[:,2]/np.maximum(d[:,0],1)*f+W/2-.5)/2));Y=np.int32(np.round((H*.77-d[:,1]/np.maximum(d[:,0],1)*f-.5)/2))
 return X,Y
for k in order:
 folder=p/('skyline-consensus-'+k+'-515');rep=json.load(open(folder/'report-private.json'));a=np.load(folder/'mesh-continuous-private.npz');V=a['positions'];T=a['triangles'];uv=a['uv'];C=V[T].mean(1);A=np.asarray(Image.open(folder/'native-color-alpha.png').convert('RGBA'));H,W=A.shape[:2];D=np.load(p/'skyline-consensus-514'/(rep['sourceId']+'-refined-private.npz'));cov=D['consensusSupport'];x,y=project(C,rep,W,H);x=np.clip(x,0,cov.shape[1]-1);y=np.clip(y,0,cov.shape[0]-1);keep=np.ones(len(T),bool) if k=='center' else cov[y,x].copy()
 for prev in accepted:
  rp=prev['rep'];H0,W0=prev['alpha'].shape;y0,x0=None,None;xx,yy=project(C,rp,W0,H0);m=(xx>=0)&(yy>=0)&(xx<prev['depth'].shape[1])&(yy<prev['depth'].shape[0]);ix=np.flatnonzero(m);alpha=prev['alpha'][2*yy[ix],2*xx[ix]]>0;dep=prev['depth'][yy[ix],xx[ix]]
  # If an earlier observed frontal surface covers this direction, admit
  # secondary only if behind it by enough to show a disocclusion.
  reject=alpha&np.isfinite(dep)&(C[ix,0]<dep+45.);keep[ix[reject]]=False
  dist,_=prev['tree'].query(C,k=1,workers=2);keep &= dist>5.0
 TT=T[keep];used=np.unique(TT);remap=np.full(len(V),-1,'i4');remap[used]=np.arange(len(used));np.savez_compressed(out/(k+'-mesh-private.npz'),positions=V[used],uv=uv[used],triangles=remap[TT].astype('i4'))
 # Exact triangle UV support. Dilation 2 pixels avoids raster rule cracks,
 # native source alpha still determines visible photographic silhouette.
 mask=np.zeros((H,W),'u1');pixel=np.stack([uv[:,0]*W,(1-uv[:,1])*H],-1)
 for t in TT:cv2.fillConvexPoly(mask,np.round(pixel[t]).astype('i4'),255)
 mask=cv2.dilate(mask,np.ones((3,3),'u1'));A=A.copy();A[...,3]=np.minimum(A[...,3],mask);Image.fromarray(A).save(out/(k+'-color-alpha.png'),compress_level=5)
 accepted.append({'rep':rep,'alpha':A[...,3],'depth':D['depthX'],'tree':cKDTree(C[keep])})
 rows.append({'anchor':k,'candidateTriangles':len(T),'retainedTriangles':len(TT),'nativeVisiblePixels':int((A[...,3]>0).sum()),'sourceId':rep['sourceId']});print(rows[-1],flush=True)
(out/'report.json').write_text(json.dumps({'anchors':rows,'limits':'Static secondary disocclusion candidate, no color synthesis. Source projection overlap is approximate, nearest inferred central faces retained; independent rendering still required.'},indent=2))
