"""Fit ground-anchored front height only from relative projected thickness.
No native base or XY adjustment, source absolute elevation treated as unknown."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
N=json.load((P/'nearfield-seat-wall-exact-native-meshes-private.json').open());V=np.array(N['objects'][0]['vertices']).reshape(-1,2,3);base=V[np.arange(len(V)),np.argmin(V[:,:,2],axis=1)];top=V[np.arange(len(V)),np.argmax(V[:,:,2],axis=1)]
M=json.load((P/'nearfield-seat-relative-train-marks-private.json').open());assert M['role']=='train'
C={c['row']:c for c in json.load((P/'nearfield-wall-relative-train-cameras-private.json').open())}
# Smooth end transitions guard physically connected adjacent seat endpoints.
n=len(base);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(base[:,:2],axis=0),axis=1))];w=np.minimum(np.clip(s/1,0,1),np.clip((s[-1]-s)/1,0,1))
def predict(c,x,delta):
 O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame'])
 def proj(v):
  r=(v-O)@A.T;uv=np.array(c['principal'])+c['focal']*r[:,:2]/r[:,2:];i=np.argsort(uv[:,0]);return uv[i]
 t=top.copy();t[:,2]+=w*delta;a=proj(t);b=proj(base)
 if not max(a[:,0].min(),b[:,0].min())<=x<=min(a[:,0].max(),b[:,0].max()):return None
 return float(np.interp(x,b[:,0],b[:,1])-np.interp(x,a[:,0],a[:,1]))
def resid(x):
 out=[]
 for k,marks in M['rows'].items():
  c=C[int(k)]
  for a,t,b in marks:
   y=predict(c,a,float(x[0]));assert y is not None;out.append(y-(b-t))
 return np.array(out)
fit=least_squares(resid,[.08],bounds=([0],[.22]),loss='soft_l1',f_scale=2,max_nfev=60);delta=float(fit.x[0]);baseE=abs(resid([0]));fitE=abs(resid([delta]))
out=dict(deltaHeightM=delta,relativeNativeLengthM=float(s[-1]),nativeMedianHeightM=float(np.median(top[:,2]-base[:,2])),newMedianHeightM=float(np.median(top[:,2]+w*delta-base[:,2])),trainingComparisons=len(baseE),priorMAE=float(baseE.mean()),candidateMAE=float(fitE.mean()),priorMedian=float(np.median(baseE)),candidateMedian=float(np.median(fitE)),trainingPass=bool(fitE.mean()<=.85*baseE.mean()),transitionEndM=1.,heldGates=dict(minimumViews=2,minComparisonsPerView=3,pooledMAERelativeMax=.90,perViewMAERelativeMax=1.05,absoluteCandidateMedianMaxPx=3.0),limits='Only relative source cap/base pixel separation; absolute datum not fit or claimed. Existing base and XY exactly fixed, smooth 1m endpoint transition. New held sources must separately pass. No geometry mutation or actual render.')
(P/'nearfield-seat-relative-height-frozen-private.json').write_text(json.dumps(out,indent=2));print(out)
