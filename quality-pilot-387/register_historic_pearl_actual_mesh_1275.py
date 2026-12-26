"""Calibrate close historic Pearl panoramas to known architectural sphere
centers and published diameters. Reject false antenna-tip interpretation.
Only sphere-center direction controls fit camera; silhouette widths and
capsule are separate checks. Whole reserve colors remain excluded from
texture generation. Source camera positions uncertain; bounded radial
adjustment and rigid angular registration, not a survey."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269')
M={q['index']:q for q in json.load(open(p/'manifest-private.json'))};prior=json.load(open(p/'pearl-spherical-controls-1272-private.json'));O={q['index']:q['observedQuarterNative'] for q in prior}
# Two whole reserve panoramas use only 2 sphere centers for camera alignment,
# not their colors, width, or roof as fitting data.
O.update({14:[[1143,99],[1143,135],[1115,135],[1170,135],[1145,258],[1115,258],[1175,258]],47:[[389,75],[387,99],[348,99],[429,99],[377,215],[336,215],[418,215]]})
scene=json.load(open('release382/Full-scene/scene-manifest.json'));ax,az=scene['pearlLandmark']['axisXZ'];W,H=1415.,707.5
# Center positions inferred from source engineering dimensions and published
# observation levels (not a precise survey). Local ground baseline -3.4m.
geo=json.load(open(p/'prior-cp311/calibration.json'));centers=np.array([[ax,geo['heightKnotsNew'][2],az],[ax,geo['heightKnotsNew'][1],az]]);radii=[21.6,24.]
def norm(a):return a/np.linalg.norm(a,axis=-1,keepdims=True)
def ray(uv):
 uv=np.asarray(uv);t=(uv[...,0]/W-.5)*2*np.pi;e=(.5-uv[...,1]/H)*np.pi;return np.stack([np.sin(t)*np.cos(e),np.sin(e),-np.cos(t)*np.cos(e)],-1)
def basis(a,b):
 a=norm(a);n=norm(np.cross(a,b));return np.stack([a,np.cross(n,a),n],1)
def ang(a,b):return np.arccos(np.clip(np.dot(norm(a),norm(b)),-1,1))
rows=[]
for i,ob in O.items():
 q=M[i];c=q['metadata'];lon,lat=c['computed_geometry']['coordinates'];C0=np.array([(lon-121.48613468)*95183.2,c.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);a=ray(ob);obs=a[[1,4]];angle=ang(*obs);g=C0[[0,2]]-[ax,az];g/=np.linalg.norm(g)
 def cam(x):
  C=C0.copy();C[[0,2]]+=g*x[0];C[1]+=x[1];return C
 def fun(x):
  z=centers-cam(x);return [(ang(*z)-angle)*900,x[0]*.09,x[1]*.3]
 fit=least_squares(fun,[0,0],bounds=([-22.,-3.],[22.,3.]),loss='soft_l1',f_scale=2)
 C=cam(fit.x);Wv=norm(centers-C)
 # Rigid two-direction fit (Kabsch), no nonrigid warp to exact image points.
 H0=obs.T@Wv;u,_,v=np.linalg.svd(H0);M0=v.T@np.diag([1,1,np.linalg.det(v.T@u.T)])@u.T;A=obs@M0.T
 centerErr=[float(np.degrees(ang(x,y))) for x,y in zip(A,Wv)]
 width=[]
 for j,k in enumerate([1,4]):
  rr=(ang(a[k],a[k+1])+ang(a[k],a[k+2]))/2.;dist=np.linalg.norm(centers[j]-C);radius=float(dist*np.sin(rr));width.append({'observedRadiusM':radius,'existingMeshRadiusM':radii[j],'differenceM':radius-radii[j]})
 rows.append({'index':i,'id':q['id'],'role':q['role'],'cameraWorldM':C.tolist(),'providerCameraWorldM':C0.tolist(),'panoToWorld':M0.tolist(),'radialAdjustmentM':float(fit.x[0]),'heightAdjustmentM':float(fit.x[1]),'centerErrorDeg':centerErr,'independentWidthCheck':width,'observedQuarterNative':ob})
 print(i,q['role'],fit.x, np.round(centerErr,3),[round(z['observedRadiusM'],2) for z in width],flush=True)
rep={'centersXYZ':centers.tolist(),'radiiM':radii,'sourceDimensions':'Existing CP311 georegistered sphere centers and CP313 production geometry radii 21.6m/24m. https://github.com/SamS581/shanghai-bund/commit/4dd42e1f695a72b9d880eb2a4ea9fa342b9aaa3b; civil engineering published 45m/50m corroboration.','rows':[{k:v for k,v in x.items() if k not in ['cameraWorldM','providerCameraWorldM','panoToWorld','observedQuarterNative']} for x in rows],'limits':'Manual photogrammetric orientation from approximate fixed geometry and source center controls. Camera center bounded ±22m radial, ±3m height. Independent angular widths demonstrate accuracy limits. Historic 2017 structural appearance only; current lighting not transferred as exact evidence.'}
(p/'pearl-registration-1275-private.json').write_text(json.dumps({'centersXYZ':centers.tolist(),'radiiM':radii,'rows':rows},indent=2));(p/'pearl-registration-1275-public.json').write_text(json.dumps(rep,indent=2))
