"""Deterministic interior-support gradient, compositing and split-state check."""
import torch,numpy as np
from train_photoreal_adaptive import TiledCPU, params, optim, densify
torch.set_num_threads(2);torch.manual_seed(17)
p=torch.tensor([[9.217,10.321,.127,.013,.161,.313,.2,.6,.9,2],[11.132,9.623,.143,.017,.107,.423,.8,.2,.1,3]],requires_grad=True)
bg=torch.tensor([.3,.4,.5]);out,trans=TiledCPU.apply(p,bg,22,22)
weights=torch.zeros_like(out);weights[6:14,7:15,:]=torch.rand(8,8,3)
(out*weights).sum().backward()
errs=[]
# Avoid support threshold boundaries when finite differencing piecewise rasterization.
for i in range(2):
 for j in range(9):
  eps=1e-4;a=p.detach().clone();b=a.clone();a[i,j]+=eps;b[i,j]-=eps
  o=TiledCPU.apply(a,bg,22,22)[0];v=TiledCPU.apply(b,bg,22,22)[0]
  fd=float(((o-v)*weights).sum()/(2*eps));an=float(p.grad[i,j]);errs.append(abs(fd-an)/max(.1,abs(an)))
assert max(errs)<.02,max(errs)
# The analytic color at a chosen overlapping pixel, including background.
x,y=10,10;s=p.detach().numpy();expected=np.zeros(3);T=1.
for v in s:
 dx=x-v[0];dy=y-v[1];a=min(.99,v[5]*np.exp(-.5*(v[2]*dx*dx+2*v[3]*dx*dy+v[4]*dy*dy)))
 expected+=T*a*v[6:9];T*=1-a
expected+=T*bg.numpy()
assert np.max(np.abs(out.detach().numpy()[y,x]-expected))<1e-6
assert abs(float(trans[y,x])-T)<1e-6
# Adam moments survive an adaptive update while changed parents/children are zeroed.
n=20;model=params(dict(means=np.zeros((n,3),np.float32),scales=np.full((n,3),-2,np.float32),
 quats=np.tile([1.,0,0,0],(n,1)),opacities=np.zeros(n),sh=np.zeros((n,9,3))),"cpu")
op=optim(model);sum(v.square().sum()+.1*v.sum() for v in model.values()).backward();op.step()
new,no,stat=densify(model,op,torch.arange(n).float(),torch.ones(n)*3,n+4,.2)
assert stat==dict(before=20,pruned=0,added=4,after=24)
for k in new:
 assert no.state[new[k]]['exp_avg'].shape==new[k].shape
 assert torch.all(no.state[new[k]]['exp_avg'][-4:]==0)
 assert torch.allclose(new[k][0],model[k][0])
print({'interior_gradient_max_relative_error':max(errs),'compositing_max_abs_error':float(np.max(np.abs(out.detach().numpy()[y,x]-expected))),'adaptive_state':stat})
from train_photoreal_adaptive import masked_dssim
a=torch.rand(64,64,3);mask=torch.ones(64,64,dtype=torch.bool);mask[20:40,20:40]=False;b=a.clone();b[~mask]=1-b[~mask]
assert abs(float(masked_dssim(a,a,mask)))<1e-7
assert abs(float(masked_dssim(a,b,mask)))<1e-7
assert float(masked_dssim(a,1-a,mask))>.1
print('masked structural loss identity and dynamic-pixel isolation passed')
