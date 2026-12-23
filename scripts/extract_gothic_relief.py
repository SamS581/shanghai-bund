"""Derive centimetre-scale relative facade relief from calibrated 2026 video.
Absolute position is approximate, so remove the dominant measured plane before
using relief on the independently mapped building front."""
import sys,json,base64,gzip,numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=np.load(sys.argv[1]);d=p['depth'];h,w=d.shape;yy,xx=np.indices(d.shape);ray=np.stack([xx,yy,np.ones_like(xx)],2)@np.linalg.inv(p['K']).T;P=((ray*d[:,:,None]-p['t'])@p['R'])@p['A'].T+p['T']
origin=np.array([5.935,327.49]);angle=.4252638;n=np.array([np.cos(angle),-np.sin(angle)]);t=np.array([np.sin(angle),np.cos(angle)])
D=P[:,:,[0,2]]-origin;z=D@t;delta=D@n;y=P[:,:,1];valid=p['valid']&p['wall']&(z>-16.08)&(z<16.08)&(y>0)&(y<22)&(abs(delta)<7)
Z=z[valid];Y=y[valid];X=delta[valid];rng=np.random.default_rng(2026);best=None
for _ in range(600):
 a,b=rng.choice(len(Z),2,replace=False)
 if abs(Z[a]-Z[b])<2:continue
 slope=(X[b]-X[a])/(Z[b]-Z[a]);inter=X[a]-slope*Z[a]
 if abs(slope)>.4:continue
 err=abs(X-(slope*Z+inter));count=(err<.28).sum()
 if best is None or count>best[0]:best=count,slope,inter
_,slope,inter=best
res=X-(slope*Z+inter)
# Robustly center one measured wall plane; retain the relief only where
# supported by source pixels. The UV coordinate remains physical along front.
W,H=161,111;ix=np.clip(np.rint((Z+16.08)/32.16*(W-1)).astype(int),0,W-1);iy=np.clip(np.rint(Y/22*(H-1)).astype(int),0,H-1)
groups={}
for x,y,val in zip(ix,iy,res):
 if abs(val)<1.1:groups.setdefault((y,x),[]).append(val)
a=np.zeros((H,W));count=np.zeros((H,W))
for (y,x),vals in groups.items():a[y,x]=np.clip(np.median(vals),-.55,.55);count[y,x]=len(vals)
known=count>=2;dist,nearest=distance_transform_edt(~known,return_indices=True);filled=a[tuple(nearest)]*np.clip(1-dist/4,0,1);filled=np.clip(gaussian_filter(filled,1.8)*.42,-.16,.16);q=np.rint(filled*100).astype('int8')
out={'width':W,'height':H,'bottom':0,'top':22,'frontWidth':32.16,'samples':int(valid.sum()),'measuredCells':int(known.sum()),'planeInliers':int(best[0]),'relativeRangeM':[float(np.min(filled)),float(np.max(filled))],'valuesGzipCM':base64.b64encode(gzip.compress(q.tobytes(),mtime=0)).decode(),'warning':'Smoothed, conservatively scaled video-derived displacement after local plane centering, approximate 0.2 m grid; not a survey.'}
open('data/reconstruction/no6-relief.json','w').write(json.dumps(out,separators=(',',':'))+'\n');print({k:v for k,v in out.items() if k!='valuesGzipCM'})
