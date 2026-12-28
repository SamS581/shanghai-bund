"""Fit approximate perspective direction and a common focal length from
distant, manually associated skyline marks in nearby dusk/night photos.
Different cameras are separated by several meters; this is an angular
registration trial, not recovered metric structure or calibrated radiometry.
Keep the predeclared Pearl Tower upper sphere entirely out of the fit."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
M=json.loads((R/'nearby-night-skylines-marks-private.json').read_text());w,h=330.,248.;c=np.array([w/2,h/2]);f0=14/36*w
def rays(p):
 a=(np.array(p)-c)/f0;return np.c_[a,np.ones(len(a))]
def project(row,p,params):
 j=0 if row=='0' else 1;f=params[0]/36*w;v=params[1+j*3:4+j*3];d=rays(p)@cv2.Rodrigues(v)[0].T
 return d[:,:2]/d[:,2,None]*f+c
def fun(p):
 vals=[]
 for row,g in M.items():
  d=np.array([a['dusk']for a in g['train']]);n=np.array([a['night']for a in g['train']]);vals.extend((project(row,d,p)-n).ravel())
 # Small prior regularization leaves enough freedom for source pose uncertainty.
 vals.extend((p[1:]*.8).tolist());return vals
p=least_squares(fun,np.r_[14.,np.zeros(6)],bounds=([10.,*([-0.35]*6)],[28.,*([0.35]*6)]),loss='soft_l1',f_scale=2.).x
results={};private={'focalMm':float(p[0]),'rotationVectorsRelativeTo14mmCompassedSource':{},'views':{}}
for row,g in M.items():
 j=0 if row=='0' else 1;private['rotationVectorsRelativeTo14mmCompassedSource'][row]=p[1+3*j:4+3*j].tolist();rec={}
 for part in ('train','reserve'):
  data=g.get(part,[])
  if not data:continue
  d=np.array([a['dusk']for a in data]);n=np.array([a['night']for a in data]);v=project(row,d,p);err=np.linalg.norm(v-n,axis=1)
  rec[part]={'count':len(err),'priorPx':np.linalg.norm(d-n,axis=1).tolist(),'fitPx':err.tolist()};private['views'].setdefault(row,{})[part]={'observed':n.tolist(),'projected':v.tolist()}
 results[row]=rec
 image=Image.open(R.parent/'signal-day-night-source-audit-1689/acquired-lighting-private'/g['file']).convert('RGB').resize((660,496));draw=ImageDraw.Draw(image)
 for part in ('train','reserve'):
  for o,v in zip(private['views'][row].get(part,{}).get('observed',[]), private['views'][row].get(part,{}).get('projected',[])):
   x,y=np.array(o)*2;u,z=np.array(v)*2;col='cyan' if part=='train' else 'yellow';draw.ellipse((x-3,y-3,x+3,y+3),outline=col,width=1);draw.line((x,y,u,z),fill=col,width=1);draw.line((u-5,z,u+5,z),fill=col,width=2);draw.line((u,z-5,u,z+5),fill=col,width=2)
 image.save(R/f'nearby-night-optical-fit-{row}-private.jpg',quality=93)
pub={'limits':'Distant angular matching between neighboring dusk panorama and independent night photo; hand-marked blurred landmarks, unknown exact camera translation/exposure and possible distortion. Pixel units at 330-wide preview. The Pearl upper sphere was excluded from fit.','focalEquivalentMm':float(p[0]),'results':results}
(R/'nearby-night-optics-fit-public.json').write_text(json.dumps(pub,indent=2));(R/'nearby-night-optics-fit-private.json').write_text(json.dumps(private,indent=2));print(json.dumps(pub,indent=2))
