"""Register a geotagged 2024 licensed daytime skyline photo with actual
physical landmark control points. Source colors unused in pose solve. Hold
Jin Mao spire and Pearl small sphere out of fitting to test model consistency.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,math
from scipy.optimize import least_squares
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';S=J/'signal-daylight-commons-1704';O=J/'signal-day-skyline-1706';O.mkdir(exist_ok=True)
d=json.load(open(J/'checkpoint-733-journey-geographic-and-source.json'))['originWGS84'];f=np.load(J/'signal-native-night-1695/current-skyline-night-triangles-private.npz');T,I=f['T'],f['L'];a=T[I==1099].reshape(-1,3);p=T[I==1100].reshape(-1,3);pcenter=np.median(p[:,:2],axis=0)
landmarks={}
for label,k in [('SWFCtop',0),('ShanghaiTop',1095),('JinMaoSpire',1111)]:
 v=T[I==k].reshape(-1,3);c=(v.min(0)+v.max(0))/2;z=a[np.linalg.norm(a[:,:2]-c[:2],axis=1)<65];m=z[:,2].max();landmarks[label]=np.median(z[z[:,2]>m-2],axis=0).astype(float)
landmarks['PearlTip']=np.median(p[p[:,2]>p[:,2].max()-1],axis=0).astype(float)
# Sphere geometric axis inferred from radial profile of explicit measured mesh.
rad=np.linalg.norm(p[:,:2]-pcenter,axis=1)
for nm,lo,hi in [('PearlLargeSphere',250,300),('PearlSmallSphere',340,360)]:
 q=p[(p[:,2]>lo)&(p[:,2]<hi)];rr=np.linalg.norm(q[:,:2]-pcenter,axis=1);zy=q[rr>np.percentile(rr,95),2];landmarks[nm]=np.r_[pcenter,np.median(zy)]
# manual marks on 1200x675 resized original photo, held-out reserve marks frozen.
obs={'PearlTip':[183,124],'PearlLargeSphere':[172,298],'PearlSmallSphere':[177,231],'ShanghaiTop':[906,71],'SWFCtop':[849,226],'JinMaoSpire':[783,253]}
train=['PearlTip','PearlLargeSphere','ShanghaiTop','SWFCtop'];reserve=['PearlSmallSphere','JinMaoSpire']
q=next(x for x in json.load(open(S/'commons-originals-public.json'))if x['number']==165);lat,lon=map(float,q['gps']);C0=np.array([(lon-d['lon'])*d['metersPerDegLon'],-(d['lat']-lat)*d['metersPerDegLat'],-2.5])
W,H=1200,675;F0=W*28/36
def model(x,keys):
 yaw,pitch,roll,logf=x[:4];C=C0+x[4:7];f=np.array([math.cos(pitch)*math.cos(yaw),math.cos(pitch)*math.sin(yaw),math.sin(pitch)]);r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r);down=-np.cross(r,f);rr=math.cos(roll)*r+math.sin(roll)*down;dd=-math.sin(roll)*r+math.cos(roll)*down
 Q=np.stack([rr,dd,f],axis=1);pts=(np.stack([landmarks[k]for k in keys])-C)@Q;F=F0*np.exp(logf);xy=pts[:,:2]/pts[:,2,None]*F+[W/2,H/2]
 return xy,C,Q,F
def err(x,keys,reg=True):
 a,C,Q,F=model(x,keys);e=(a-np.array([obs[k]for k in keys])).ravel()
 if reg:return np.r_[e,x[4:6]*.25,x[6]*1.0,x[3]*10.]
 return e
b=np.array([1.4,.6,.25,.35,12,12,3]);x0=np.array([.4,.12,0,0,0,0,0]);x=least_squares(lambda v:err(v,train),x0,bounds=(-b,b),loss='soft_l1',f_scale=2.,max_nfev=400).x
keys=list(obs);a,C,Q,F=model(x,keys);e=np.linalg.norm(a-np.array([obs[k]for k in keys]),axis=-1);r={'name':'commons-165-day','W':4032,'H':2268,'centerBlender':C.tolist(),'rightBlender':Q[:,0].tolist(),'downBlender':Q[:,1].tolist(),'forwardBlender':Q[:,2].tolist(),'fx':float(F*4032/1200),'fy':float(F*4032/1200),'cx':2016.,'cy':1134.,'trainLandmarks':train,'reserveLandmarks':reserve,'trainMedianPx1200':float(np.median([e[keys.index(k)]for k in train])),'reserveMedianPx1200':float(np.median([e[keys.index(k)]for k in reserve])),'perLandmarkPx':{k:float(err)for k,err in zip(keys,e)},'cameraPriorBlender':C0.tolist(),'translationCorrectionM':x[4:7].tolist(),'focalPrior35mmEquivalent':28,'source':q,'limits':'Geotag and EXIF focal prior; control correspondences physical model skyline landmarks, not exact surveyed camera. Independent landmark reserve differs from unseen whole-photo holdout; no source colors used in fitting.'}
(O/'commons165-calibration-private.json').write_text(json.dumps(r,indent=2))
(O/'commons165-calibration-public.json').write_text(json.dumps({k:v for k,v in r.items()if k not in ['centerBlender','rightBlender','downBlender','forwardBlender','cameraPriorBlender','translationCorrectionM']},indent=2))
im=Image.open(S/'commons-165-original.jpg').resize((W,H),Image.Resampling.LANCZOS);dr=ImageDraw.Draw(im)
for k,(xx,yy),p0 in zip(keys,a,[obs[k]for k in keys]):
 col='#6bff10'if k in reserve else '#00ffff';dr.ellipse((p0[0]-4,p0[1]-4,p0[0]+4,p0[1]+4),outline='#ffb300',width=2);dr.line((p0[0],p0[1],xx,yy),fill=col,width=2);dr.ellipse((xx-3,yy-3,xx+3,yy+3),outline=col,width=2);dr.text((xx+5,yy+4),k,fill=col)
im.save(O/'commons165-calibration-proof-private.jpg',quality=90);print(json.dumps(r,indent=2))
