"""Coarse atmospheric contrast fit from licensed historic NW 118F image.
Use original orientation and 3 clearly visible Pearl spheres to constrain
an illustrative pinhole camera. These are collinear landmarks and
estimated deck position; not a survey-grade camera or atmospheric model.
Separate source photo and derivative crop data remain private."""
import json,numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageOps
from scipy.optimize import least_squares
from pathlib import Path
D=Path(__file__).resolve().parent/'journey-expansion-1493'/'shanghai-118f-single-skin-candidate';O=D/'atmosphere-reference-1614';O.mkdir(exist_ok=True)
q=json.load(open(D/'shanghai-118f-single-skin-public.json'));C=np.array(q['cameras']['northwest-near']['cameraWorldM'])
P=json.load(open(D.parent/'pearl-tower-physical-1546/pearl-tower-1546-public.json'));cx,cz=P['axisXZ'];base=P['baseYAssumed']
W=950;I=ImageOps.exif_transpose(Image.open(D/'reference-private/cotopaxi-nw.jpg')).convert('RGB');H=round(W*I.height/I.width);a=np.asarray(I.resize((W,H))).astype(float)/255.
# Picks in normalized 950px preview, small sphere, upper sphere, lower sphere.
uv=np.array([[824,312],[819,375.5],[811,534.]])
V=np.array([[cx,base+P[k],cz] for k in ['topSphereCenterHeightM','upperSphereCenterHeightM','lowerSphereCenterHeightM']])
def axes(x):
 yaw,tilt,roll,f=x
 fw=np.array([np.sin(yaw)*np.cos(tilt),np.sin(tilt),-np.cos(yaw)*np.cos(tilt)])
 rt=np.cross(fw,[0,1,0]);rt/=np.linalg.norm(rt);up=np.cross(rt,fw)
 rr=rt*np.cos(roll)+up*np.sin(roll);uu=up*np.cos(roll)-rt*np.sin(roll)
 return fw,rr,uu
def project(x):
 fw,rt,up=axes(x);dv=V-C;z=dv@fw;return np.c_[W/2+x[3]*(dv@rt)/z,H/2-x[3]*(dv@up)/z]
def res(x):return np.r_[(project(x)-uv).ravel(),(x[3]-W*29/36)*.025]
fit=least_squares(res,[np.deg2rad(290),-.27,0.,W*29/36],bounds=([np.deg2rad(240),-.9,-.35,600],[np.deg2rad(355),.2,.35,1000]))
fw,rt,up=axes(fit.x);f=fit.x[3]
def ray(x,y):return fw+(x-W/2)/f*rt-(y-H/2)/f*up
def dist(x,y,Y=20):
 v=ray(x,y);return (Y-C[1])/v[1]*np.linalg.norm(v) if v[1]<0 else np.inf
lin=np.where(a<.04045,a/12.92,((a+.055)/1.055)**2.4)
luma=lin@np.array([.2126,.7152,.0722]);local=luma-gaussian_filter(luma,3.0)
samples=[]
# Observed built-up land only: no water/sky, avoid Pearl and foreground.
# x170..730 and y164..332 span near-to-far historic city blocks.
for y in range(176,333,16):
 for x in range(176,721,24):
  p=local[y-9:y+9,x-9:x+9];dd=[dist(x,y,Y) for Y in [0,20,60]]
  if not np.isfinite(dd).all() or dd[1]<1000 or dd[1]>16000:continue
  samples.append([x,y,dd[1],np.sqrt(np.mean(p*p)),float(np.mean(luma[y-9:y+9,x-9:x+9])),dd[0],dd[2]])
samples=np.array(samples);bins=np.array([1000,1800,2500,3500,5000,7500,11000,16000]);rows=[]
for lo,hi in zip(bins,bins[1:]):
 z=samples[(samples[:,2]>=lo)&(samples[:,2]<hi)]
 if len(z)>=5:rows.append({'distanceRangeM':[int(lo),int(hi)],'n':len(z),'medianEstimatedDistanceM':float(np.median(z[:,2])),'medianLocalContrastLinear':float(np.median(z[:,3])),'medianLuminanceLinear':float(np.median(z[:,4]))})
if len(rows)>1:
 d=np.array([r['medianEstimatedDistanceM']for r in rows]);cc=np.array([r['medianLocalContrastLinear']for r in rows]);coef=np.polyfit(d,np.log(np.maximum(cc,1e-5)),1);beta=float(np.clip(-coef[0],.00008,.0008))
else:coef=[float('nan')];beta=.00028
# Source haze colour from sky immediately above diffuse city horizon,
# distinct from brightest clouds. Source same-weather photo only.
sky=np.median(a[95:135,180:710].reshape(-1,3),axis=0);air=np.where(sky<=.04045,sky/12.92,((sky+.055)/1.055)**2.4)
r={'source':'https://commons.wikimedia.org/wiki/File:View_from_Shanghai_Tower_Observation_Deck.jpg','license':'CC BY-SA 4.0','referencePreviewWidth':W,'assumedCameraWorldM':C.tolist(),'trainingSpherePicksPx':uv.tolist(),'sphereWorldXYZ':V.tolist(),'fitYawTiltRollDeg':np.rad2deg(fit.x[:3]).tolist(),'fitFocalPixels':float(f),'approximateReprojectionErrorsPx':np.linalg.norm(project(fit.x)-uv,axis=1).tolist(),'distanceBands':rows,'fittedContrastBetaPerM':float(-coef[0]),'boundedTestBetaPerM':beta,'airlightSRGB':sky.tolist(),'airlightLinearRGB':air.tolist(),'limits':'Three collinear features and approximate interior camera location; relative distance estimate via a 20m city-surface plane, not measured atmospheric extinction. Contrast changes include texture resolution and building mix. Airlight median from single licensed reference; no image embedded. Use for candidate render with same geometry, not claimed independent accurate photometry.'}
(O/'atmospheric-evidence-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
