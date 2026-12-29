"""Recover bounded calibrated skyline facade grid supplemented by measured track triangles from wider Pudong skyline
feature tracks. Reject long, cross-depth and near-horizontal triangles.
Texture from multiple training views; unknowns transparent, no invented roof
outline or missing building reconstruction."""
import json,zipfile,io,numpy as np,cv2,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import maximum_filter,gaussian_filter,distance_transform_edt
from scipy.spatial import Delaunay,cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-middle-pudong-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]],np.float32);D=json.load(open(R/'original-corridor-middle-pudong-tracks-private.json'));Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];q=next(v for v in C if v['row']==83);O=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);f=q['focalPx'];pr=np.array(q['principal']);W=np.array([p['world']for p in D]);v=(W-O)@B@A.T;px=pr+f*v[:,:2]/v[:,2:];ranges=np.linalg.norm(W-O,axis=1);good=(ranges>350)&(ranges<1600)&(px[:,0]>0)&(px[:,0]<1099)&(px[:,1]>4)&(px[:,1]<405);W=W[good];px=px[good];ranges=ranges[good]
# Infer local depth only within 48 native-crop pixels of one or more
# calibrated tracks. Cluster nearby depth readings about the nearest one
# and reject discontinuity bridges when selecting triangles. This creates
# approximate bounded surfaces, separate from strictly measured relief.
measuredCount=len(W);X,Y=np.meshgrid(np.arange(2,1099,4),np.arange(6,405,4));grid=np.c_[X.ravel(),Y.ravel()].astype(float)
kd=cKDTree(px);dd,ii=kd.query(grid,k=6);dv=((W-O)@B@A.T)[:,2];z=dv[ii];near=z[:,0];close=(dd<65)&(abs(z-near[:,None])<.10*near[:,None]);weight=np.where(close,1/(dd+3.)**2,0.);ok=(dd[:,0]<48)&(close.sum(1)>=1)&(weight.sum(1)>0)
z0=(weight*z).sum(1)/np.maximum(weight.sum(1),1e-8);g=grid[ok];depth=z0[ok];gr=np.c_[(g-pr)/f,np.ones(len(g))]@A@B.T;new=O+gr*depth[:,None];W=np.concatenate([W,new]);px=np.concatenate([px,g]);ranges=np.linalg.norm(W-O,axis=1);print('measured tracks',measuredCount,'bounded inferred grid vertices',len(g),flush=True)
# Prefer best correspondence if projected samples nearly duplicate.
key=np.round(px*2).astype(int);_,ix=np.unique(key,axis=0,return_index=True);W=W[ix];px=px[ix];ranges=ranges[ix];tri=Delaunay(px);S=tri.simplices;V=W[S];P2=px[S];d=ranges[S];pe=np.stack([np.linalg.norm(P2[:,i]-P2[:,(i+1)%3],axis=1)for i in range(3)],-1);we=np.stack([np.linalg.norm(V[:,i]-V[:,(i+1)%3],axis=1)for i in range(3)],-1);n=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]);nz=abs(n[:,2])/np.linalg.norm(n,axis=1).clip(1e-8);area=abs(np.cross(P2[:,1]-P2[:,0],P2[:,2]-P2[:,0]))*.5
# Preserve existing physical landmark objects; this candidate separately bounds
# inferred triangles using image extent, depth discontinuity, slope and edge length.
cent=P2.mean(1);approved=(pe.max(1)<50)&(np.ptp(d,axis=1)<.09*np.median(d,axis=1))&(nz<.82)&(area>1.5)&(we.max(1)<100)&(cent[:,1]<400)
assert approved.sum()>=30,(len(S),int(approved.sum()))
x0,x1,y0,y1=0,1100,0,410;nu,nv=1760,656;xx,yy=np.meshgrid(x0+(np.arange(nu,dtype=np.float32)+.5)*(x1-x0)/nu,y0+(np.arange(nv,dtype=np.float32)+.5)*(y1-y0)/nv);p2=np.stack([xx,yy],-1);simp=tri.find_simplex(p2);inside=(simp>=0)&approved[np.clip(simp,0,len(S)-1)];safe=np.clip(simp,0,len(S)-1);bary=np.einsum('...ij,...j->...i',tri.transform[safe,:2],p2-tri.transform[safe,2]);bary=np.concatenate([bary,1-bary.sum(-1,keepdims=True)],-1);world=np.sum(W[S[safe]]*bary[...,None],axis=-2).astype(np.float32)
# Work only supported geometry pixels instead of entire atlas projections.
flat=np.flatnonzero(inside);xyz=world.reshape(-1,3)[flat];colors=[];gates=[];dists=[]
for c in C:
 row=c['row'];assert c['part']=='train';im=cv2.imread(str(R/f'original-corridor-middle-pudong-{row}-train-source-private.jpg'))[...,::-1].copy();p=P[row];camera=(B@np.asarray(c['cameraLocalM'])).astype(np.float32);M=np.asarray(c['cameraFrame'],np.float32);v=(xyz-camera)@B@M.T;px0=np.asarray(c['principal'])+c['focalPx']*v[:,:2]/v[:,2:]
 # Building labels plus a small source actual-color non-sky gate, without
 # allowing sky pixels on projected triangles.
 W0,H0=c['resolution'];gx,gy=np.meshgrid(np.arange(W0,dtype=np.float32)+.5,np.arange(H0,dtype=np.float32)+.5);dr=np.stack([(gx-c['principal'][0])/c['focalPx'],(gy-c['principal'][1])/c['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 X=(gx-W0/2)/W0;Y=(gy-H0/2)/H0;design=np.stack([np.ones_like(X),X,Y,X*X,Y*Y,X*Y],-1);m=(label==10)&(gy<370);x00=design[m][::6];rgb=im[m][::6].astype(np.float32)/255.;beta=np.linalg.lstsq(x00,rgb,rcond=None)[0];err=np.mean(abs(x00@beta-rgb),axis=1);ok=err<.045;beta=np.linalg.lstsq(x00[ok],rgb[ok],rcond=None)[0];sky=design@beta;nonSky=np.mean(abs(im.astype(np.float32)/255.-sky),-1)>.055;mask=maximum_filter((label==2)|(label==6),size=7)&nonSky&(gy<406)&(gy>8)
 mx=px0[:,0].reshape(1,-1).astype(np.float32)-.5;my=px0[:,1].reshape(1,-1).astype(np.float32)-.5
 # OpenCV remap destination max dimension 32767; use small batches.
 col=[];gate=[]
 for j in range(0,len(flat),24000):
  a=mx[:,j:j+24000];b=my[:,j:j+24000];col.append(cv2.remap(im,a,b,cv2.INTER_LINEAR).reshape(-1,3));gate.append(cv2.remap(mask.astype(np.uint8),a,b,cv2.INTER_NEAREST).ravel()>0)
 col=np.concatenate(col);gate=np.concatenate(gate);ok=gate&(v[:,2]>200)&(px0[:,0]>1)&(px0[:,0]<W0-1)&(px0[:,1]>1)&(px0[:,1]<405);colors.append(col);gates.append(ok);dists.append(np.linalg.norm(v,axis=-1));del design,sky,dr,r,label,L,mask,nonSky,v,px0,im
T=np.stack(colors);Q=np.stack(gates);Ds=np.stack(dists);anchor=next(i for i,c in enumerate(C)if c["row"]==83);tex=np.zeros((nv*nu,3),np.uint8);mask=np.zeros(nv*nu,bool);silhouette=np.zeros(nv*nu,bool);single=np.zeros(nv*nu,bool)
for a in range(0,len(flat),20000):
 b=min(a+20000,len(flat));c=T[:,a:b].astype(np.float32)/255;q0=Q[:,a:b]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(q0[...,None],c,np.nan),axis=0)
 err=np.mean(abs(c-med),-1);ok=q0&(err<.075);good=ok.sum(0)>=3;pick=np.argmin(np.where(ok,Ds[:,a:b]+250*err,np.inf),axis=0);best=np.take_along_axis(T[:,a:b],pick[None,...,None],axis=0)[0];shape=q0.sum(0)>=4;fallback=shape&~good;best[fallback]=np.uint8(np.clip(np.nan_to_num(med[fallback],nan=0.)*255,0,255));one=q0[anchor]&(q0.sum(0)>=2)&~good;best[one]=T[anchor,a:b][one];tex[flat[a:b]]=best;mask[flat[a:b]]=good;silhouette[flat[a:b]]=shape|good|one;single[flat[a:b]]=one
tex=tex.reshape(nv,nu,3);mask=mask.reshape(nv,nu);silhouette=silhouette.reshape(nv,nu);single=single.reshape(nv,nu);assert mask.sum()>1000
ind=distance_transform_edt(~silhouette,return_distances=False,return_indices=True);tex[~silhouette]=tex[ind[0][~silhouette],ind[1][~silhouette]];alpha=gaussian_filter(silhouette.astype(np.float32),.52)*silhouette
Image.fromarray(tex).save(R/'original-corridor-middle-pudong-skyline-anchor-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(alpha*255)).save(R/'original-corridor-middle-pudong-skyline-anchor-mask-private.png')
F=S[approved].tolist();uv=np.c_[(px[:,0]-x0)/(x1-x0),1-(px[:,1]-y0)/(y1-y0)]
# Keep true triangulated coordinates; small candidate offset applied only
# in isolated Blender builder if necessary for z-fighting, not in fit.
rec=dict(vertices=W.tolist(),faces=F,uv=uv.tolist(),sourceTrackVertices=measuredCount,inferredGridVertices=int(len(g)),candidateVertices=len(W),qualifiedTriangles=len(F),rejectedTriangles=int((~approved).sum()),corroboratedTexels=int(mask.sum()),silhouetteFallbackTexels=int((silhouette&~mask&~single).sum()),anchorColorOnlyTexels=int(single.sum()),eligibleTexels=int(inside.sum()),trainingViews=len(C),limits='Experimental broad inferred scenery grid within 48 native-crop pixels of one or more source tracks. >=3 independent color agreement is measured; separately >=4 silhouette-only support uses median color, or anchor training color if >=2 source silhouettes support it. Unknowns transparent. Not surveyed geometry; anchor-only texture is visually motivated. Existing skyline remains separate.')
(R/'original-corridor-middle-pudong-skyline-anchor-prep-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items()if k not in ('vertices','faces','uv')})
