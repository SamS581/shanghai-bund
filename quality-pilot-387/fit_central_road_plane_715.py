"""Use only training stereo road-class pixels to locate the actual lower
street carriageway and grade in the central historic-front block."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
p=Path('quality-pilot-387');out=p/'central-road-715';out.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -95<q['cameraLocalM'][2]<185];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
P=[];cam=[]
for i,q in enumerate(poses):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];idx=d['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=(ray@np.array(q['rotationCameraToWorld']).T)*d['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));l=L[np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1)]
 off=np.interp(X[:,2],E[:,0],E[:,1])-X[:,0];sel=(l==0)&(d['agree']>=1)&(X[:,2]>-40)&(X[:,2]<150)&(off>13)&(off<62)&(X[:,1]<-.5)&(X[:,1]>-8.)&(d['depth']<90)
 P.append(X[sel]);cam.append(np.full(sel.sum(),i,dtype='i4'))
P=np.concatenate(P);cam=np.concatenate(cam);print('road points',len(P),flush=True)
rows=[];rng=np.random.default_rng(715)
for z in np.arange(-30,151,20):
 V=P[abs(P[:,2]-z)<15];ids=cam[abs(P[:,2]-z)<15];off=np.interp(V[:,2],E[:,0],E[:,1])-V[:,0]
 if len(V)<100:continue
 Q=V[:,[0,2]];y=V[:,1];sample=rng.choice(len(V),min(len(V),12000),replace=False)
 def fun(a):return Q[sample]@a[:2]+a[2]-y[sample]
 init=np.r_[0.,0.,np.median(y)];a=least_squares(fun,init,bounds=([-.10,-.10,-12.],[.10,.10,3.]),loss='soft_l1',f_scale=.30).x
 err=abs(Q@a[:2]+a[2]-y);valid=err<.55
 V=V[valid];ids=ids[valid];off=off[valid];rows.append({'stationZ':float(z),'planeYXZ':a.tolist(),'actualDepthSamples':len(V),'distinctTrainingCameras':len(np.unique(ids)),'medianAbsPlaneErrorM':float(np.median(err[valid])),'observedOffsetQuantilesM':np.percentile(off,[5,25,50,75,95]).tolist(),'yMedian':float(np.median(V[:,1]))})
np.savez_compressed(out/'road-depth-715-private.npz',positions=P.astype('f4'),cameraIndex=cam)
(out/'fit-report-715-private.json').write_text(json.dumps({'rows':rows,'rawRoadDepthSamples':len(P),'limits':'Road semantic and stereo agreement; quantiles are observed road portions, not exact curb boundaries; plane approximate, occluded traffic excluded.'},indent=2));print(rows,flush=True)
