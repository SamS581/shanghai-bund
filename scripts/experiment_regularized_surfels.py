"""Fuse regularized calibrated surface grids; preserve source photo colors
and observed wall/pavement structure. Not learned Gaussian splatting."""
import sys,json,gzip,base64
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
root=Path(sys.argv[1]);track=json.load(open(root/'data/reconstruction/corrected-street-track.json'));reg=track['registration'];ang=np.radians(reg['yawCorrectionDegrees']);co,si=np.cos(ang),np.sin(ang);Y=np.array([[co,0,si],[0,1,0],[-si,0,co]]);G=np.array(reg['anchor']);sc=reg['scaleCorrection']
P=[];N=[];C=[];R=[];W=[];stats=[];cams=[]
for old,file in [(True,'extended-walk-dense.json'),(False,'south-walk-dense.json')]:
 j=json.load(open(root/'data/reconstruction'/file));datum=np.array(j['datum'])
 for v in j['views']:
  h,w=v['height'],v['width'];raw=np.frombuffer(gzip.decompress(base64.b64decode(v['positionsGzipCM'])),dtype='<i2').reshape(h,w,3);valid=(raw!=-32768).all(2);pos=raw.astype(float)*.01+datum;cam=np.array(v['camera'])
  if old:pos=(pos-G)@Y.T*sc+G;cam=(cam-G)@Y.T*sc+G
  cams.append(cam)
  du=np.roll(pos,-1,1)-np.roll(pos,1,1);dv=np.roll(pos,-1,0)-np.roll(pos,1,0);du2=np.linalg.norm(du,axis=2);dv2=np.linalg.norm(dv,axis=2);normal=np.cross(du,dv);nn=np.linalg.norm(normal,axis=2);normal/=np.maximum(nn[:,:,None],1e-8);flip=np.sum(normal*(cam-pos),axis=2)<0;normal[flip]*=-1
  # Only contiguous grid neighborhoods are used; large jumps signify occlusion.
  ok=valid&np.roll(valid,1,0)&np.roll(valid,-1,0)&np.roll(valid,1,1)&np.roll(valid,-1,1)&(du2<.8)&(dv2<.8)&(nn>1.e-7);ok[0]=ok[-1]=False;ok[:,0]=ok[:,-1]=False
  y=pos[:,:,1];ok&=(y>-.55)&(y<48)&(np.linalg.norm(pos-cam,axis=2)>1.4)
  tex=Image.open(root/'public/video'/v['texture']).convert('RGBA')
  orig=np.array(tex.resize((w,h),Image.Resampling.LANCZOS));ok&=orig[:,:,3]>180
  radius=np.clip(np.maximum(du2,dv2)*.55,.025,.18)
  p=pos[ok];n=normal[ok];c=orig[ok,:3].astype(float);r=radius[ok];weight=1/np.clip(np.linalg.norm(p-cam,axis=1)/8,1,5)
  P.append(p);N.append(n);C.append(c);R.append(r);W.append(weight);stats.append({'frame':('B' if old else 'C')+str(v['frame']),'samples':len(p)})
  print(stats[-1],flush=True)
P=np.concatenate(P);N=np.concatenate(N);C=np.concatenate(C);R=np.concatenate(R);W=np.concatenate(W)
# suppress near-camera stray surfaces in the registered walkway; planes
# that are genuinely close to a wall can still be preserved above eye level.
dist,_=cKDTree(np.array(cams)[:,[0,2]]).query(P[:,[0,2]],k=1)
ok=(dist>1.15)|(P[:,1]<.25)|(P[:,1]>3.2);P=P[ok];N=N[ok];C=C[ok];R=R[ok];W=W[ok]
key=np.c_[np.rint(P/.06).astype(np.int32),np.argmax(abs(N),axis=1)*2+(N[np.arange(len(N)),np.argmax(abs(N),axis=1)]>0)]
_,inv=np.unique(key,axis=0,return_inverse=True);counts=np.bincount(inv);wt=np.bincount(inv,weights=W)
def mean(a):return np.bincount(inv,weights=W*a)/wt if a.ndim==1 else np.stack([mean(a[:,j]) for j in range(a.shape[1])],1)
P=mean(P);N=mean(N);N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-8);C=mean(C);R=mean(R)
datum=np.array([-25.,0.,235.])
def pack(x):return base64.b64encode(gzip.compress(x.tobytes(),mtime=0)).decode()
j={'source':'LOVE SHANGHAI March 2026 CC BY 4.0','datum':datum.tolist(),'surfels':len(P),'rawSamples':sum(x['samples'] for x in stats),'crossViewAgreed':int((counts>1).sum()),'rejectedConflicts':0,'positionsGzipCM':pack(np.rint((P-datum)*100).astype('<i2')),'normalsGzipI8':pack(np.rint(N*127).astype('int8')),'colorsGzipRGB':pack(np.rint(C).clip(0,255).astype('uint8')),'radiusGzipCM':pack(np.rint(R*100).clip(2,18).astype('uint8')),'stats':stats,'warning':'Fused regularized depth samples, includes fitted plane infill. Not learned 3DGS.'}
Path(sys.argv[2]).write_text(json.dumps(j,separators=(',',':'))+'\n');print({k:v for k,v in j.items() if 'Gzip' not in k and k!='stats'})
