"""Source-only training photometric evidence around one directly observed
promenade lamp. Robust ground fit from cross-supported depth; same world cells
across static source camera rays. Apparent color, not calibrated BRDF/power."""
import io,zipfile,json,collections,numpy as np
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
from scipy.stats import spearmanr
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for f in ('middle-lamp-along-train-cameras-private.json','middle-pier-extra-along-train-cameras-private.json')for q in json.load((P/f).open())};M=json.load((P/'middle-promenade-lamp-shade-train-marks-private.json').open());AA=[];bb=[]
for r,q in M.items():
 c=C[int(r)];O=B@np.asarray(c['cameraLocalM']);A=np.asarray(c['nativeFrame']);d=np.r_[(np.asarray(q)-np.array(c['principal']))/c['focal'],1.]@A;d/=np.linalg.norm(d);J=np.eye(3)-np.outer(d,d);AA.append(J);bb.append(J@O)
L=np.linalg.lstsq(np.concatenate(AA),np.concatenate(bb),rcond=None)[0];err=[]
for r,q in M.items():
 c=C[int(r)];v=(L-B@np.array(c['cameraLocalM']))@np.array(c['nativeFrame']).T;uv=np.array(c['principal'])+c['focal']*v[:2]/v[2];err.append(float(np.linalg.norm(uv-q)))
print('lamp train errors',np.round(err,2),'mean',np.mean(err),flush=True)
train=[]
for row in range(68,97):
 p=poses[row]
 if p['role']!='train':continue
 d=np.load(io.BytesIO(Z.read(f'depth/{p["id"]}.npz')));h,w=d['shape'];y,x=np.divmod(d['index'],w);t=((x+.5)/w-.5)*2*np.pi;e=(.5-(y+.5)/h)*np.pi;l=np.stack([-np.sin(t)*np.cos(e),np.sin(e),np.cos(t)*np.cos(e)],-1);r=l@np.array(p['rotationCameraToWorld']).T;O=B@np.array(p['cameraLocalM']);world=O+r@B.T*d['depth'][:,None];lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{p["id"]}-labels.png'))));lh,lw=lab.shape;cl=lab[np.clip(((y+.5)/h*lh).astype(int),0,lh-1),np.clip(((x+.5)/w*lw).astype(int),0,lw-1)];q=(world[:,0]>11)&(world[:,0]<21)&(world[:,1]>-82)&(world[:,1]<-47)&(world[:,2]<.5)&(world[:,2]>-3)&(d['agree']>=2)&(cl==0)
 if q.sum()<50:continue
 im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{p["id"]}-rgb.webp'))).convert('RGB'));ih,iw=im.shape[:2];col=im[np.clip(((y[q]+.5)/h*ih).astype(int),0,ih-1),np.clip(((x[q]+.5)/w*iw).astype(int),0,iw-1)]/255.;train.append(np.c_[world[q],np.full(q.sum(),row),col]);print(row,int(q.sum()),flush=True)
T=np.concatenate(train);origin=np.median(T[:,:2],axis=0);A=np.c_[T[:,:2]-origin,np.ones(len(T))];fit=least_squares(lambda p:A@p-T[:,2],[0,0,-1.9],loss='soft_l1',f_scale=.1);res=T[:,2]-A@fit.x;keep=abs(res)<.19;T=T[keep];print('ground points',len(T),'median',np.median(abs(res)),'p90',np.percentile(abs(res),90),flush=True)
# 0.25m cells, actual static measured rows only. No extrapolated color.
key=np.floor(T[:,:2]/.25).astype(int);b=collections.defaultdict(list)
for k,q in zip(key,T):b[(tuple(k),int(q[3]))].append(q[4:])
cell=collections.defaultdict(list);N=np.array([-fit.x[0],-fit.x[1],1.]);N/=np.linalg.norm(N)
for (k,row),q in b.items():
 xy=(np.asarray(k)+.5)*.25;P0=np.r_[xy,(xy-origin)@fit.x[:2]+fit.x[2]];O=B@np.array(poses[row]['cameraLocalM']);li=L-P0;dist=np.linalg.norm(li);li/=dist;v=O-P0;v/=np.linalg.norm(v);half=li+v;half/=np.linalg.norm(half);angle=float(np.arccos(np.clip(half@N,-1,1)));col=np.median(q,axis=0);lum=float(col@np.array([.2126,.7152,.0722]));warm=float(col[0]-col[2]);cell[k].append(dict(row=row,luma=lum,warm=warm,angleRad=angle,lightDistanceM=dist,color=col.tolist()))
# Paired same cells: one sample near specular alignment and one far, selected by angle only.
pairs=[]
for k,rows in cell.items():
 if len(rows)<4:continue
 a,b=min(rows,key=lambda x:x['angleRad']),max(rows,key=lambda x:x['angleRad'])
 if a['angleRad']>.5 or b['angleRad']-a['angleRad']<.25 or a['lightDistanceM']>12:continue
 # both must be neither saturated nor dark, no color threshold for apparent relative change
 if min(a['luma'],b['luma'])<.12 or max(a['luma'],b['luma'])>.95:continue
 pairs.append(dict(cell=list(map(int,k)),near=a,far=b,lumaDelta=a['luma']-b['luma'],warmDelta=a['warm']-b['warm']))
print('pairs',len(pairs),'positive lum',np.mean([q['lumaDelta']>0 for q in pairs])if pairs else None,'median lum/warm',np.median([q['lumaDelta']for q in pairs])if pairs else None,np.median([q['warmDelta']for q in pairs])if pairs else None,flush=True)
report=dict(lampPoint=L.tolist(),lampTrainErrorsPx=err,groundOriginXY=origin.tolist(),groundPlane=fit.x.tolist(),groundSampleCount=len(T),groundMedianAbsResidualM=float(np.median(abs(res))),groundP90AbsResidualM=float(np.percentile(abs(res),90)),cells=len(cell),pairedCells=pairs,gate=dict(minPairs=100,minPositiveLumaFraction=.65,minMedianLumaDelta=.03,minMedianWarmDelta=.015),limits='Uncalibrated image-color response, actual ground static source depth samples, lamp centroid apparent source only. Paired common cells may still be affected by camera exposure, transient shadows, multiple lights, subcell stone seams, and tone mapping. Not direct measured BRDF or power.')
(P/'middle-promenade-ground-reflectance-training-private.json').write_text(json.dumps(report,indent=2))
