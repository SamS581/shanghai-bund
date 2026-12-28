"""Restrict the already bounded landmark warp to its central-colonnade
and arch neighborhood, leaving all flanks/lower facade pixel-exact."""
from pathlib import Path
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(R/'asia-club-wall0-relief-warp-private.npz');flow=q['flow'].copy();u,v=np.meshgrid(np.linspace(0,1,257),np.linspace(0,1,257))
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
mask=smooth((u-.245)/.065)*smooth((.79-u)/.075)*smooth((v-.52)/.085)*smooth((1-v)/.025)
flow*=mask[...,None]
flow[np.linalg.norm(flow,axis=-1)<.00012]=0
def jac(f):
 a=f[...,0];b=f[...,1];return (1+np.gradient(a,axis=1)*256)*(1+np.gradient(b,axis=0)*256)-np.gradient(a,axis=0)*256*np.gradient(b,axis=1)*256
scale=1.
while jac(flow).min()<.65 and scale>.7:flow*=.95;scale*=.95
assert jac(flow).min()>.60
out={k:q[k]for k in q.files};out['flow']=flow;np.savez_compressed(R/'asia-club-wall0-relief-compact-warp-private.npz',**out)
(R/'asia-club-wall0-relief-compact-public.json').write_text(json.dumps({'limits':'Compact support inside central facade region, lower and flank atlas fixed. Nonfolding smooth fade; same source landmarks.','nonzeroGridFraction':float(np.mean(np.linalg.norm(flow,axis=-1)>1e-9)),'minJacobian':float(jac(flow).min()),'scale':scale},indent=2))
print('nonzero',np.mean(np.linalg.norm(flow,axis=-1)>1e-9),'minJacobian',jac(flow).min(),'scale',scale)
