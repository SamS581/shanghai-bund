"""Native RGB frontal photographic city mesh from the training-only swept
world-X map. Refine silhouette against the native photo; no fill of unknown
color. Geometry is fixed in world space and has explicit inferred areas."""
import json,sys,cv2,math,numpy as np,importlib.util
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(2)
p=Path('quality-pilot-387');d=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('crop',p/'prepare_skyline_sweep_502.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
rep=json.load(open(d/'report.json'));q=next(q for q in mod.poses if q['id']==rep['trainingAnchorId']);C=np.asarray(q['cameraLocalM']);D=np.load(p/'skyline-consensus-514'/(rep['trainingAnchorId']+'-refined-private.npz'));F=D['depthX'].astype('f4');photo=D['alpha'];known=D['valid'];H,W=F.shape
# Native full-photo crop, twice the stereo resolution.
A,L=mod.prepare(q,W*2,H*2);hh,ww=L.shape;Y,X=np.mgrid[:hh,:ww];cy=hh*.77;f=ww/(2*math.tan(math.radians(95)/2))
coarse=cv2.resize(photo.astype('u1'),(ww,hh),interpolation=cv2.INTER_NEAREST)>0
# Estimate smooth sky RGB as a robust polynomial of image coordinates, using
# actual sky-class pixels well away from skyline. High-resolution colors
# allow edge matting beyond coarse semantic boundaries.
bgmask=(L==10)&(Y<cy-5)&(cv2.dilate(coarse.astype('u1'),np.ones((21,21),'u1'))==0)
xx=(X/ww-.5).astype('f4');yy=(Y/hh-.5).astype('f4');sel=bgmask&(Y%5==0)&(X%5==0)
def phi(x,y):
 return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,x*x*x,x*x*y,x*y*y,y*y*y],-1)
B=phi(xx[sel],yy[sel]);rgb=A[sel].astype('f4');keep=np.ones(len(rgb),bool)
for _ in range(3):
 w=np.linalg.lstsq(B[keep],rgb[keep],rcond=None)[0];err=np.linalg.norm(B@w-rgb,axis=1);keep=err<np.percentile(err,85)
sky=(phi(xx,yy)@w).astype('f4');diff=np.mean(np.abs(A.astype('f4')-sky),axis=2)
band=cv2.dilate(coarse.astype('u1'),np.ones((23,23),'u1'))>0
core=cv2.erode(coarse.astype('u1'),np.ones((9,9),'u1'))>0
mask=np.zeros((hh,ww),'u1');mask[band]=cv2.GC_PR_BGD;mask[band&(diff>8)]=cv2.GC_PR_FGD;mask[core&(diff>6)]=cv2.GC_FGD;mask[(Y>cy+14)|(X>=1860)]=cv2.GC_BGD
bg=np.zeros((1,65),np.float64);fg=bg.copy()
cv2.grabCut(A,mask,None,bg,fg,3,cv2.GC_INIT_WITH_MASK);alpha=(mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)
# Preserve thin tower edges strongly different from sky near observed shape.
alpha|=(band&(diff>19)&(Y<cy+12)&(X<1860))
# Remove tiny isolated components unsupported by coarse outline.
n,lab,stats,ctr=cv2.connectedComponentsWithStats(alpha.astype('u1'),8);keep=np.zeros(n,bool)
for i in range(1,n):
 keep[i]=stats[i,cv2.CC_STAT_AREA]>=18 and np.any(coarse&(lab==i))
alpha=keep[lab]
# Remove sky-colored components connected to actual open sky, including pale
# label-edge wedges. Preserve disconnected blue glass and enclosed openings.
skyLike=(diff<7.0)&(Y<cy-4)
num,skyLab,ss,_=cv2.connectedComponentsWithStats(skyLike.astype('u1'),8)
bad=np.zeros(num,bool)
for ii in range(1,num):
 if ss[ii,cv2.CC_STAT_AREA]>16 and np.any((skyLab==ii)&(~band)):bad[ii]=True
alpha &= ~bad[skyLab]
# Bank is visibly continuous at the observed waterline; retain original
# photographic pixels in this narrow coastal strip, not synthetic fill.
for xx0 in range(min(1858,ww)):
 ya=np.flatnonzero(alpha[:,xx0])
 if not len(ya):continue
 lo=max(int(cy-21),int(ya.max())-2);hi=min(int(cy+5),hh)
 if lo<hi and ya.max()>cy-32:alpha[lo:hi,xx0]=True
RGBA=np.concatenate([A,np.uint8(alpha[...,None])*255],axis=2);Image.fromarray(RGBA).save(out/'native-color-alpha.png',compress_level=5)
# Fill only geometry from nearest confident trained depth. Smooth within
# locally similar depth blocks but retain discontinuities. No color fill.
valid=np.isfinite(F);dist,ind=distance_transform_edt(~valid,return_indices=True);fill=F[tuple(ind)];depth=cv2.resize(fill,(ww,hh),interpolation=cv2.INTER_LINEAR)
# Dense grid 4 native pixels (2 stereo pixels) + alpha texture. Neighbor
# discontinuity split reduces stretched tri surfaces when moving.
step=4;ny=hh//step+1;nx=ww//step+1;u=np.minimum(np.arange(nx)*step,ww-1);v=np.minimum(np.arange(ny)*step,hh-1);U,V=np.meshgrid(u,v);Z=depth[V,U];wx=Z;wy=C[1]+(cy-(V+.5))/f*(Z-C[0]);wz=C[2]+((U+.5)-ww/2)/f*(Z-C[0]);pos=np.stack([wx,wy,wz],-1).reshape(-1,3).astype('f4');uv=np.stack([(U+.5)/ww,1-(V+.5)/hh],-1).reshape(-1,2).astype('f4')
# Mesh covers exact alpha texture with small support margin; avoid creating
# triangles in sky. Split severe depth jumps; record rejected surface.
co=cv2.dilate(alpha.astype('u1'),np.ones((9,9),'u1'))>0
active=co[V,U].reshape(-1);idd=np.arange(nx*ny).reshape(ny,nx)
T=np.concatenate([np.stack([idd[:-1,:-1],idd[1:,:-1],idd[:-1,1:]],-1).reshape(-1,3),np.stack([idd[1:,:-1],idd[1:,1:],idd[:-1,1:]],-1).reshape(-1,3)],0)
T=T[np.any(active[T],axis=1)];jump=np.ptp(pos[T,0],axis=1);validtri=jump<145.
# Additional near-depth connecting triangles are inferred. Use all with
# jump <=145, leaving true large depth discontinuities transparent.
# Save continuous triangles as a separately tested inferred edge fill.
fullT=T.copy();fullUsed=np.unique(fullT);fullRemap=np.full(len(pos),-1,'i4');fullRemap[fullUsed]=np.arange(len(fullUsed))
np.savez_compressed(out/'mesh-continuous-private.npz',positions=pos[fullUsed],triangles=fullRemap[fullT].astype('i4'),uv=uv[fullUsed])
T=T[validtri];used=np.unique(T);remap=np.full(len(pos),-1,'i4');remap[used]=np.arange(len(used));T=remap[T].astype('i4');pos=pos[used];uv=uv[used]
np.savez_compressed(out/'mesh-private.npz',positions=pos,triangles=T,uv=uv)
report={'trainingOnly':True,'sourceId':q['id'],'photoForegroundPixels':int(alpha.sum()),'nativeTextureSize':[ww,hh],'meshVertices':len(pos),'meshTriangles':len(T),'droppedDepthJumpTriangles':int((~validtri).sum()),'acceptedStereoDepthPixels':int(known.sum()),'skyMatteMedianResidualRGB':float(np.median(diff[bgmask])),'sourceCameraWorldM':C.tolist(),'limits':'Native photo texture and three-anchor cross-supported depth refinement, with explicit near-consensus and nearest-depth inferred completion. No rear surfaces or other lighting modes. Render independent holdout/translated views before selection.'}
(out/'report-private.json').write_text(json.dumps(report,indent=2));print(report)
