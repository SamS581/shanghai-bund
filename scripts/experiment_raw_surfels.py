"""Fuse observed static view-aligned dense samples into textured 3D surfels.
This is a calibrated multi-view surface representation, not learned 3DGS.
Cross-view depth agreement rejects inconsistent samples where overlapping
views observe the same portion of the scene."""
import argparse,base64,gzip,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('old',type=Path);p.add_argument('south',type=Path);p.add_argument('track',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
track=json.load(open(a.track));reg=track['registration'];theta=np.radians(reg['yawCorrectionDegrees']);sc=reg['scaleCorrection'];co,si=np.cos(theta),np.sin(theta);Y=np.array([[co,0,si],[0,1,0],[-si,0,co]]);G=np.array(reg['anchor'])
views=[]
for root,block in [(a.old,'B'),(a.south,'C')]:
 for file in sorted(root.glob('dense-*.npz')):
  ref=int(file.stem.split('-')[-1]);q=np.load(file);K=q['K'];R=q['R'];t=q['t'];depth=q['depth'];mask=q['mask'];wall=q['wall'];ground=q['ground'];valid=q['valid'];rgb=q['rgb'];conf=q['confidence']
  A=q['A'];T=q['T'];factor=1.
  if block=='B':A=Y@A;T=(T-G)@Y.T*sc+G;factor=sc
  h,w=depth.shape;yy,xx=np.indices((h,w));ray=np.stack([xx,yy,np.ones_like(xx)],2)@np.linalg.inv(K).T
  smooth=median_filter(depth,3);raw=((ray*smooth[:,:,None]-t)@R)@A.T*factor+T
  cam=(-R.T@t)@A.T*factor+T
  # The intended surface masks are only static stone/paving. Remove
  # apparent above-ground samples inside ground masks (people/vehicles).
  y=raw[:,:,1];valid=valid&(wall|(ground&(y>-.7)&(y<.55)))
  # Reject extreme local depths and depth discontinuities before normals.
  dx=np.roll(raw,-1,axis=1)-np.roll(raw,1,axis=1);dy=np.roll(raw,-1,axis=0)-np.roll(raw,1,axis=0)
  sx=np.linalg.norm(dx,axis=2)*.5;sy=np.linalg.norm(dy,axis=2)*.5;normal=np.cross(dx,dy);ln=np.linalg.norm(normal,axis=2);normal/=np.maximum(ln[:,:,None],1.e-9)
  flip=np.sum(normal*(cam-raw),axis=2)<0;normal[flip]*=-1
  valid&=(ln>1e-8)&(sx<.19)&(sy<.19)&(y>-2)&(y<45)&(raw[:,:,0]>-115)&(raw[:,:,0]<145)&(raw[:,:,2]>95)&(raw[:,:,2]<430)
  radius=np.clip(np.maximum(sx,sy)*1.3,.022,.09)
  valid&=(depth>2.2)
  valid&=((wall&(np.abs(normal[:,:,1])<.68))|(ground&(np.abs(normal[:,:,1])>.65)))
  views.append(dict(name=block+str(ref),K=K,R=R,t=t,A=A,T=T,factor=factor,cam=cam,depth=depth,mask=mask,valid=valid,color=rgb,conf=conf,position=raw,normal=normal,radius=radius))
pts=[];cols=[];normals=[];radii=[];weights=[];stats=[]
for v in views:
 # Two-pixel stride for compact full route, with local surfel footprint.
 mask=v['valid'];P=v['position'][mask];N=v['normal'][mask];C=v['color'][mask].astype(float);R=v['radius'][mask];conf=v['conf'][mask].astype(float)
 weight=np.clip(conf,.1,1);agreement=np.zeros(len(P),'uint8');conflict=np.zeros(len(P),'uint8');colorSum=C*weight[:,None];colorWeight=weight.copy()
 for other in views:
  if other is v or np.linalg.norm(v['cam']-other['cam'])>32:continue
  local=(P-other['T'])@other['A']/other['factor'];cam=local@other['R'].T+other['t'];z=cam[:,2];uv=cam@other['K'].T
  x=np.rint(uv[:,0]/np.maximum(z,.001)).astype(int);y=np.rint(uv[:,1]/np.maximum(z,.001)).astype(int);h,w=other['depth'].shape
  valid=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h);idx=np.flatnonzero(valid);idx=idx[other['valid'][y[idx],x[idx]]]
  if len(idx)==0:continue
  zz=other['depth'][y[idx],x[idx]];delta=z[idx]-zz;tol=np.maximum(.22,.045*zz)
  agree=idx[abs(delta)<tol];bad=idx[delta< -tol*1.7] # predicted foreground but other sees farther: possible floating outlier
  agreement[agree]+=1;conflict[bad]+=1
  if len(agree):
   ow=np.clip(other['conf'][y[agree],x[agree]],.1,1)*.6;colorSum[agree]+=other['color'][y[agree],x[agree]]*ow[:,None];colorWeight[agree]+=ow
 ok=(conflict<2)|(agreement>0);color=colorSum/colorWeight[:,None];wt=weight*(1+agreement*.5)
 stats.append({'frame':v['name'],'samples':len(P),'cross_view_agreed':int((agreement>0).sum()),'rejected_conflicts':int((~ok).sum())})
 print(stats[-1],flush=True)
 pts.append(P[ok]);normals.append(N[ok]);cols.append(color[ok]);radii.append(R[ok]);weights.append(wt[ok])
P=np.concatenate(pts);N=np.concatenate(normals);C=np.concatenate(cols);R=np.concatenate(radii);W=np.concatenate(weights)
# Average close samples within 10 cm voxels, preserve wall/ground normal groups.
vox=np.rint(P/.055).astype(np.int32);major=np.argmax(abs(N),axis=1);signed=np.sign(N[np.arange(len(N)),major]);keys=np.c_[vox,major*2+(signed>0)]
_,inverse=np.unique(keys,axis=0,return_inverse=True);count=int(inverse.max()+1)
def average(x):
 if x.ndim==1:return np.bincount(inverse,weights=x*W,minlength=count)/np.bincount(inverse,weights=W,minlength=count)
 return np.stack([average(x[:,i]) for i in range(x.shape[1])],1)
P=average(P);N=average(N);N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-8);C=average(C);R=average(R)
# Reject above-ground floating points in the measured camera corridor.
cam=np.array([v['cam'] for v in views]);path=cKDTree(cam[:,[0,2]]);dist,_=path.query(P[:,[0,2]],k=1);ok=(dist>2.0)|(P[:,1]<.23)|(P[:,1]>3.5);P=P[ok];N=N[ok];C=C[ok];R=R[ok]
datum=np.array([-25.,0.,235.]);q=np.rint((P-datum)*100).astype('<i2');nn=np.rint(N*127).astype('int8');color=np.rint(np.clip(C,0,255)).astype('uint8');rr=np.rint(np.clip(R*100,2,9)).astype('uint8')
def pack(x):return base64.b64encode(gzip.compress(x.tobytes(),mtime=0)).decode()
out={'source':'LOVE SHANGHAI · March 2026 · CC BY 4.0','datum':datum.tolist(),'surfels':len(P),'rawSamples':sum(t['samples'] for t in stats),'crossViewAgreed':sum(t['cross_view_agreed'] for t in stats),'rejectedConflicts':sum(t['rejected_conflicts'] for t in stats),'positionsGzipCM':pack(q),'normalsGzipI8':pack(nn),'colorsGzipRGB':pack(color),'radiusGzipCM':pack(rr),'stats':stats,'warning':'Not learned Gaussian splatting. Surface discs are fused calibrated depth samples, with limited view support. Missing surfaces are not invented.'}
a.output.write_text(json.dumps(out,separators=(',',':'))+'\n')
print({k:v for k,v in out.items() if k not in ['positionsGzipCM','normalsGzipI8','colorsGzipRGB','radiusGzipCM','stats']},flush=True)
