"""Audit physical ground and capture-eye heights against original calibrated
static training stereo. No heldout whole photos, no fitted adjustment."""
import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');m=json.load(open('release382/Full-scene/scene-manifest.json'))
def gy(X):
 x,z=X[:,0],X[:,2];a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
rows=[];allerr=[]
for q in json.load(open('capture/poses.json'))['poses']:
 if q['role']!='train':continue
 file=Path('capture/depth')/(q['id']+'.npz')
 if not file.exists():continue
 a=np.load(file);H,W=a['shape'];ix=a['index'];d=a['depth'];ag=a['agree'];u=(ix%W+.5)/W;v=(ix//W+.5)/H;th=u*2*np.pi;ph=(.5-v)*np.pi
 R=np.asarray(q['rotationCameraToWorld']);ray=np.stack([np.sin(th)*np.cos(ph),np.sin(ph),-np.cos(th)*np.cos(ph)],-1)@R.T
 C=np.asarray(q['cameraLocalM']);X=C+ray*d[:,None]
 im=Image.open(Path('capture/train')/(q['id']+'-labels.png'));lab=np.asarray(im.resize((int(W),int(H)),Image.Resampling.NEAREST)).ravel()[ix]
 # Near ground only, trusted semantic road/sidewalk static, downward world ray,
 # horizontal radial extent within 7m; no distant road or building surfaces.
 dist=np.linalg.norm(X[:,[0,2]]-C[[0,2]],axis=-1);ok=np.isin(lab,[0,1])&(ag>=2)&(d>2)&(d<15)&(ray[:,1]<-.15)&(dist<6.5)
 if ok.sum()<50:continue
 err=X[ok,1]-gy(X[ok]);allerr.extend(err.tolist())
 rows.append({'station':round(C[2],1),'points':int(ok.sum()),'calibratedCaptureHeightAbovePlaneM':float(C[1]-gy(C[None])[0]),'medianMeasuredMinusPlaneM':float(np.median(err)),'medianAbsM':float(np.median(abs(err))),'p10p90M':np.percentile(err,[10,90]).tolist()})
e=np.asarray(allerr);print('support cameras',len(rows),'point count',len(e),'median residual',np.median(e),'median abs',np.median(abs(e)),'capture relative height',np.median([r['calibratedCaptureHeightAbovePlaneM'] for r in rows]));rep={'cameras':len(rows),'points':len(e),'globalMedianResidualM':float(np.median(e)),'globalMedianAbsoluteM':float(np.median(abs(e))),'captureMedianHeightAbovePlaneM':float(np.median([r['calibratedCaptureHeightAbovePlaneM'] for r in rows])),'stationResiduals':rows,'limits':'Frozen training stereo near semantic road/sidewalk, correct spherical rays, 6.5m horizontal radius. Ground grade compared to existing physical floor; capture height does not imply walking-eye setting.'};(p/'ground-vertical-420-report.json').write_text(json.dumps(rep,indent=2))
