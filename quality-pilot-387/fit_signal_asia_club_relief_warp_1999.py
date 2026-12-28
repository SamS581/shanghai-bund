"""Fit local in-plane facade feature corrections using six source-training
landmarks, holding original wall plane and surrounding facades fixed.
Texture mapping and actual nearby relief geometry receive the same smooth
warp. Whole-photo reserves only check the prior vs candidate projection."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
from scipy.interpolate import RBFInterpolator
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';D=json.loads((R/'asia-club-training-camera-private.json').read_text())['0'];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];K=np.array(D['K']);q=json.loads((R/'asia-club-wall0-landmarks-private.json').read_text());v=json.loads((R/'asia-club-atlas-audit-private.json').read_text())[D['material']];corn={}
for f in v:
 for xyz,uv in zip(f['verticesXYZ'],f['uv']):corn[tuple(uv)]=np.array(xyz)
p=corn[(0.,0.)];du=corn[(1.,0.)]-p;dv=corn[(0.,1.)]-p;normal=np.cross(du,dv);normal/=np.linalg.norm(normal)
M=json.loads((R/'asia-club-wall0-atlas-landmark-marks-private.json').read_text());w,h=M['previewSize'];marks=M['marks'];controls=[];shifts=[];report={}
def local(W):
 o=np.array(W)[[0,2,1]].copy();o[2]*=-1;return o
def proj(i,W):
 P=local(W);A=np.array(D['frame'][str(i)]);a=(P-C[i])@A.T;return a[:2]/a[2]*K[0,0]+K[:2,2]
for k,xy in marks.items():
 u0=np.array([xy[0]/w,1-xy[1]/h]);W=p+du*u0[0]+dv*u0[1];P=np.array(q[k]['boundedPoint']);Pworld=P[[0,2,1]].copy();Pworld[1]*=-1;rel=Pworld-p;ut=np.array([rel@du/(du@du),rel@dv/(dv@dv)]);controls.append(u0);shifts.append(ut-u0)
 E0=[];E1=[]
 for i in [52,53]:
  obs=np.array(q[k]['reserve'][str(i)]);E0.append(float(np.linalg.norm(proj(i,W)-obs)));E1.append(float(np.linalg.norm(proj(i,p+du*ut[0]+dv*ut[1])-obs)))
 report[k]={'priorProjectedErrorPx':E0,'candidateProjectedErrorPx':E1,'horizontalDisplacementM':float((ut[0]-u0[0])*np.linalg.norm(du)),'verticalDisplacementM':float((ut[1]-u0[1])*np.linalg.norm(dv))}
# Compact local corrective field: boundary/flanks and lower stories are
# anchored; actual feature correspondences, not a global plane move.
for u in [0,.18,.25,.78,.86,1]:
 for vv in [0,.4,.55,.72,.87,1]:
  controls.append([u,vv]);shifts.append([0.,0.])
for u in [.30,.40,.50,.60,.70,.75]:
 for vv in [0,.38,.50,1]:
  controls.append([u,vv]);shifts.append([0.,0.])
controls=np.array(controls);shifts=np.array(shifts)
rb=RBFInterpolator(controls,shifts,kernel='thin_plate_spline',smoothing=0.0015)
a=np.linspace(0,1,257);uu,vv=np.meshgrid(a,a);grid=np.stack([uu,vv],-1);flow=rb(grid.reshape(-1,2)).reshape(257,257,2)
# Zero at polygon bounds exactly and fade beyond central structural region.
fade=np.minimum(np.minimum(uu,1-uu),np.minimum(vv,1-vv));fade=np.clip(fade/.035,0,1);fade=fade*fade*(3-2*fade);flow*=fade[...,None]
flow[np.linalg.norm(flow,axis=-1)<.00012]=0
def jac(f):
 fx=f[...,0];fy=f[...,1];dxx=np.gradient(fx,axis=1)*256;dxy=np.gradient(fx,axis=0)*256;dyx=np.gradient(fy,axis=1)*256;dyy=np.gradient(fy,axis=0)*256;return (1+dxx)*(1+dyy)-dxy*dyx
scale=1.
while jac(flow).min()<.65 and scale>.65:flow*=.95;scale*=.95
det=jac(flow);assert det.min()>.60,det.min();fx=flow[...,0];fy=flow[...,1]
for name,xy in marks.items():
 u0=np.array([xy[0]/w,1-xy[1]/h]);xyg=u0*256;ix=np.clip(np.rint(xyg).astype(int),0,256);delta=flow[ix[1],ix[0]];v0=u0+delta;W=p+du*v0[0]+dv*v0[1];report[name]['actualBoundedWarpReserveErrorPx']=[float(np.linalg.norm(proj(i,W)-np.array(q[name]['reserve'][str(i)])))for i in [52,53]]
np.savez_compressed(R/'asia-club-wall0-relief-warp-private.npz',flow=flow.astype(np.float32),origin=p,du=du,dv=dv,normal=normal,controls=controls,shifts=shifts)
pub={'limits':'Training-only local in-plane feature corrections; camera reserve comparison is of atlas landmark projection, not yet actual rendered physical geometry. Original wall depth retained, nonfolding displacement field.','landmarks':report,'minimumJacobianDeterminant':float(det.min()),'globalBoundScale':scale,'maximumHorizontalDisplacementM':float(np.max(np.abs(fx))*np.linalg.norm(du)),'maximumVerticalDisplacementM':float(np.max(np.abs(fy))*np.linalg.norm(dv))}
(R/'asia-club-wall0-relief-warp-public.json').write_text(json.dumps(pub,indent=2));print(pub)
