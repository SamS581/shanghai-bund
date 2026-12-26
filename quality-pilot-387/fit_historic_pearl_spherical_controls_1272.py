"""Recover Pearl tower sphere proportions from closer historic 360 imagery.
Use the prior geographic axis and published 468m tip as camera control.
Align the observed tower meridian, without setting lower/upper sphere height;
relative angular separation and widths provide independent approximate
geometry estimates. Training 2017 sources only; no texture/appearance fitting.
Camera locations are provider metadata, not surveyed. Full reserve panoramas
remain excluded."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import minimize_scalar
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269');d=p/'pearl-1271';M={q['index']:q for q in json.load(open(p/'manifest-private.json'))};scene=json.load(open('release382/Full-scene/scene-manifest.json'));ax,az=scene['pearlLandmark']['axisXZ'];T=np.array([ax,464.6,az]);W,H=1415.,707.5
# Quarter-native reference grid (5660x2830); approximate manual tip, upper
# main sphere center/left/right, lower main sphere center/left/right.
obs={
7:[[677,102],[675,146],[652,145],[699,145],[671,260],[644,257],[697,257]],
21:[[591,102],[595,140],[568,140],[620,140],[601,255],[572,252],[631,252]],
35:[[405,82],[394,114],[358,114],[428,114],[374,234],[337,234],[410,234]],
42:[[352,66],[342,99],[305,99],[378,99],[326,215],[286,215],[364,215]],
54:[[405,64],[394,96],[352,96],[436,96],[372,213],[328,213],[415,213]],
61:[[357,58],[342,90],[302,90],[385,90],[325,203],[282,203],[370,203]]
}
def norm(a):return a/np.linalg.norm(a,axis=-1,keepdims=True)
def ray(uv):
 uv=np.asarray(uv);t=(uv[...,0]/W-.5)*2*np.pi;e=(.5-uv[...,1]/H)*np.pi;return np.stack([np.sin(t)*np.cos(e),np.sin(e),-np.cos(t)*np.cos(e)],-1)
def uv(a):
 a=norm(a);return np.array([((np.arctan2(a[0],-a[2])/(2*np.pi)+.5)%1)*W,(.5-np.arcsin(a[1])/np.pi)*H])
def basis(a,b):
 a=norm(a);n=norm(np.cross(a,b));return np.stack([a,np.cross(n,a),n],axis=1)
rows=[]
for i,O in obs.items():
 q=M[i];assert q['role']=='train-candidate';c=q['metadata'];lon,lat=c['computed_geometry']['coordinates'];C=np.array([(lon-121.48613468)*95183.2,c.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);a=ray(O);B=basis(a[0],a[4]);BW=basis(T-C,np.array([ax,0,az])-C);R=BW@B.T;A=a@R.T
 def axispoint(rr):
  # Closest distance from camera ray to known tower axis, no sphere height
  # preset. A residual indicates inconsistent approximate pose/point.
  u=rr[[0,2]];D=np.array([ax,az])-C[[0,2]];t=np.dot(u,D)/np.dot(u,u);return float(C[1]+rr[1]*t),float(np.linalg.norm(D-u*t)),float(t)
 rep={'index':i,'id':q['id'],'C':C.tolist(),'cameraToWorldCalibrated':R.tolist(),'observedQuarterNative':O,'geometry':{}}
 for name,j in [('upper',1),('lower',4)]:
  Y,miss,dist=axispoint(A[j]);angles=[float(np.arccos(np.clip(np.dot(A[j],A[m]),-1,1))) for m in [j+1,j+2]]
  rr=[float(dist*np.sin(t)) for t in angles];rep['geometry'][name]={'centerY':Y,'axisResidualM':miss,'leftRadiusM':rr[0],'rightRadiusM':rr[1],'meanApparentRadiusM':np.mean(rr)}
 rows.append(rep)
 print(i,{n:{k:round(v,2) for k,v in z.items()} for n,z in rep['geometry'].items()},flush=True)
summary={}
for n in ['upper','lower']:
 summary[n]={k:[float(np.median([r['geometry'][n][k] for r in rows])),float(np.percentile([r['geometry'][n][k] for r in rows],25)),float(np.percentile([r['geometry'][n][k] for r in rows],75))] for k in ['centerY','meanApparentRadiusM','axisResidualM']}
r={'trainingViews':len(rows),'summaryMedianP25P75':summary,'officialControl':'https://english.pudong.gov.cn/2017-07/19/c_84797.htm (published 468m overall and lower corridor 90m)','limits':'Known axis+tip control and meridian orientation. Source camera locations imperfect, manual quarter-native center approximations, roll and camera alignment not surveyed. Estimates are angular apparent radii, especially susceptible to panoramic stitching/occlusions. Historic 2017 structure only, not modern illumination or ground context. Entire two reserve photographs excluded.'}
(p/'pearl-spherical-controls-1272-public.json').write_text(json.dumps(r,indent=2));(p/'pearl-spherical-controls-1272-private.json').write_text(json.dumps(rows,indent=2));print(r)
