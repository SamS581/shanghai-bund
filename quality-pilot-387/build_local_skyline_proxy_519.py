"""Near-view photographic radiance proxy for the distant skyline ONLY.
Training source cameras bracket each predeclared test station along the route.
A local depth-varying proxy is built from independently supported world samples,
with explicit inferred fill; two real source colors projected into same 3D
surface. New source geometry is local, not claimed globally coherent.
No whole-photo holdout pixels consumed."""
import json,math,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
import importlib.util
cv2.setNumThreads(2)
p=Path('quality-pilot-387');out=p/'skyline-local-519';out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('source',p/'prepare_skyline_sweep_502.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];poses.sort(key=lambda q:q['cameraLocalM'][2])
W,H=2048,1024;f=W/(2*math.tan(math.radians(95)/2));cy=H*.77
F=np.load(p/'skyline-anchor-fusion-512/fused-world-samples-private.npz');P=F['points'];pts=P
# Fixed target positions, independent source choice from frozen TRAIN only.
targets=[-40.70,29.97,69.38,92.93,142.73,229.18]
sources={};report=[]
for z in targets:
 lower=max((q for q in poses if q['cameraLocalM'][2]<z),key=lambda q:q['cameraLocalM'][2]);upper=min((q for q in poses if q['cameraLocalM'][2]>z),key=lambda q:q['cameraLocalM'][2])
 for q in (lower,upper):
  name=q['id']
  if name in sources:continue
  C=np.asarray(q['cameraLocalM']);A,L=mod.prepare(q,W,H);# native photo silhouette assisted by label
  yy,xx=np.mgrid[:H,:W];m=np.isin(L,[2,3,4,5,6,7,8,9])&(yy<cy+18)
  # Exclude lamp/water/person labels; refine rough edges with native color.
  coarse=cv2.resize(m.astype('u1'),(W//2,H//2),interpolation=cv2.INTER_NEAREST)>0;small=cv2.resize(A,(W//2,H//2),interpolation=cv2.INTER_AREA)
  mask=np.zeros((H//2,W//2),'u1');band=cv2.dilate(coarse.astype('u1'),np.ones((11,11),'u1'))>0;sure=cv2.erode(coarse.astype('u1'),np.ones((5,5),'u1'))>0
  mask[band]=cv2.GC_PR_BGD;mask[coarse]=cv2.GC_PR_FGD;mask[sure]=cv2.GC_FGD;mask[int(cy/2+12):]=cv2.GC_BGD
  bg=np.zeros((1,65),np.float64);fg=bg.copy();cv2.grabCut(small,mask,None,bg,fg,3,cv2.GC_INIT_WITH_MASK);alpha=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD])
  # Remove known occluders by label vicinity. Retain native source alpha.
  alpha &= ~np.isin(cv2.resize(L,(W//2,H//2),interpolation=cv2.INTER_NEAREST),[1,10,11,12,13,14,15,16,17,18]) | coarse
  # Use native sky matte against locally observed outer sky. Soft pixel edges
  # avoid a hard stair-step mask; no invented RGB. 
  native=cv2.resize(alpha.astype('f4'),(W,H),interpolation=cv2.INTER_LINEAR);native=np.clip((native-.18)/.64,0,1);rgba=np.dstack([A,np.uint8(native*255)]);Image.fromarray(rgba).save(out/(name+'-rgba.png'))
  d=pts-C;u=f*d[:,2]/d[:,0]+W/2-.5;v=cy-f*d[:,1]/d[:,0]-.5;ix=np.rint(u/2).astype('i4');iy=np.rint(v/2).astype('i4')
  ok=(d[:,0]>360)&(ix>=0)&(ix<W//2)&(iy>=0)&(iy<H//2);ids=np.flatnonzero(ok);ids=ids[alpha[iy[ids],ix[ids]]]
  # Select closest supported surface in each pixel. Reproject only source-independent fusion.
  zbuf=np.full((H//2,W//2),np.inf,'f4');np.minimum.at(zbuf,(iy[ids],ix[ids]),pts[ids,0]);known=np.isfinite(zbuf);dist,nn=distance_transform_edt(~known,return_indices=True);Z=zbuf[tuple(nn)].astype('f4')
  # Local source-only repair; nearest inferred depth constrained to 390–1900,
  # no huge discontinuity across mesh in the tiny bracket range.
  Z=np.clip(Z,390,1900);Z=cv2.medianBlur(Z,5)
  Z=cv2.GaussianBlur(Z,(0,0),2.0)
  step=5;us=np.r_[np.arange(0,W,step),W-1];vs=np.arange(max(0,np.where(alpha)[0].min()*2-10),min(H,np.where(alpha)[0].max()*2+12),step)
  U,V=np.meshgrid(us,vs);Xi=cv2.remap(Z,(U/2).astype('f4'),(V/2).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);ad=Xi-C[0];pos=np.stack([Xi,C[1]+(cy-V-.5)/f*ad,C[2]+(U+.5-W/2)/f*ad],-1).reshape(-1,3).astype('f4');uv=np.stack([(U+.5)/W,1-(V+.5)/H],-1).reshape(-1,2).astype('f4');g=np.arange(U.size).reshape(U.shape);T=np.concatenate([np.stack([g[:-1,:-1],g[1:,:-1],g[:-1,1:]],-1).reshape(-1,3),np.stack([g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,3)]);active=cv2.dilate((native>.01).astype('u1'),np.ones((15,15),'u1'))[V,U].ravel()>0;T=T[np.any(active[T],axis=1)]
  np.savez_compressed(out/(name+'-mesh-private.npz'),positions=pos,uv=uv,triangles=T.astype('i4'))
  sources[name]={'C':C.tolist(),'nativeTextureSize':[W,H],'sourceId':name,'trainingRole':'train','supportedSourcePixels':int(known.sum()),'nativeAlphaPixels':int((native>.5).sum()),'triangles':len(T),'depthFill':'inferred from nearest reprojected accepted world points, smooth proxy only'}
  print('source',name,sources[name]['supportedSourcePixels'],len(T),flush=True)
 report.append({'stationZ':z,'lower':lower['id'],'upper':upper['id'],'trainingSpanM':upper['cameraLocalM'][2]-lower['cameraLocalM'][2]})
(out/'manifest-private.json').write_text(json.dumps({'sources':sources,'testBrackets':report,'limits':'View-dependent distant-only local 2.5D proxy, true measured depth samples plus inferred fill. No near photo surfaces, no camera exact holdout input, no unseen sides or different lighting. Actual novel views must be checked.'},indent=2))
print('built local source proxies',len(sources),flush=True)
