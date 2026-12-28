"""Constrain the captured closed walking path to actual toe contacts,
then make a small smooth root closure and bounded endpoint pose blend.
No invented missing locomotion; reject unacceptable seam/foot skating."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors');D=np.load(R/'scan-leg-mocap-loop-pilot.npz');V=D['vertices'].astype(float);base=D['base'];S=np.load(R/'100STYLE-neutral-loop-clip.npz');names=list(S['names']);P=S['positions'][::3];dt=float(S['dt'])*3;n=len(V);assert len(P)==n
idx={k:i for i,k in enumerate(names)};root=P[:,0];right=P[0,idx['RightHip']]-P[0,idx['LeftHip']];right[1]=0;right/=np.linalg.norm(right);basis=np.c_[right,np.cross([0,1,0],right),[0,1,0]];path=(root-root[0])@basis;path=path[:,:2]
xc=np.median(base[(base[:,2]>.77)&(base[:,2]<.92),0]);constraints=[];rhs=[];contacts={};footpoints={}
for sign,k in [(-1,'Left'),(1,'Right')]:
 q=P[:,idx[k+'Toe']];speed=np.linalg.norm(np.diff(q[:,[0,2]],axis=0),axis=1)/dt;isContact=(q[1:,1]<np.quantile(q[:,1],.25)+.025)&(speed<.30)
 mask=(base[:,2]<.09)&((base[:,0]-xc)*sign>0);indices=np.flatnonzero(mask);ankle=base[(abs(base[:,2]-.135)<.035)&((base[:,0]-xc)*sign>0)].mean(0);v=base[indices,:2]-ankle[:2];front=np.array([.25*sign,1.]);score=v@front;indices=indices[score>=np.quantile(score,.72)]
 p=np.median(V[:,indices,:2],axis=1);footpoints[k]=(p,indices);contacts[k]=isContact
 for i in np.flatnonzero(isContact):
  row=np.zeros(n);row[i]=-10;row[i+1]=10;constraints.append(row);rhs.append(-10*(p[i+1]-p[i]))
for i in range(1,n-1):
 row=np.zeros(n);row[i-1]=1.7;row[i]=-3.4;row[i+1]=1.7;constraints.append(row);rhs.append(np.zeros(2))
for i in range(n):
 row=np.zeros(n);row[i]=.45 if i else 35.;constraints.append(row);rhs.append(np.zeros(2))
# Penalize end-to-start root displacement and discontinuous correction
# velocity; then solve exactly with a small distributed residual adjustment.
row=np.zeros(n);row[0]=-80;row[-1]=80;constraints.append(row);rhs.append(-80*(path[-1]-path[0]))
row=np.zeros(n);row[0]=10;row[1]=-10;row[-2]=-10;row[-1]=10;constraints.append(row);rhs.append(np.zeros(2))
O=np.linalg.lstsq(np.array(constraints),np.array(rhs),rcond=None)[0];res=(path[-1]+O[-1])-(path[0]+O[0]);f=np.linspace(0,1,n);O-=f[:,None]*res;X=V.copy();X[:,:,:2]+=O[:,None,:];closedPath=path+O
# Make the residual pose seam continuous with short symmetric, bounded
# blending. Apply half the discrepancy at each endpoint, not a phase jump.
diff=X[-1]-X[0];maxSeam=float(np.linalg.norm(diff,axis=1).max());rms=float(np.sqrt(np.mean(diff**2)));assert maxSeam<.20,('excessive captured/retarget seam',maxSeam,rms)
width=8
for i in range(width):
 t=i/(width-1);w=.5*(1-t*t*(3-2*t));X[i]+=diff*w;X[n-1-i]-=diff*w
floorOffset=X[:,:,2].min(1);X[:,:,2]-=floorOffset[:,None];assert np.abs(X[-1]-X[0]).max()<1.e-6
stats=dict(frames=n,durationS=(n-1)*dt,sourceRootClosureM=float(np.linalg.norm(path[-1]-path[0])),maxBeforeBlendSeamVertexM=maxSeam,beforeBlendRMSM=rms,exactFinalSeamMaxM=float(np.abs(X[-1]-X[0]).max()),rootClosureM=float(np.linalg.norm(closedPath[-1]-closedPath[0])),maximumRootCorrectionM=float(np.linalg.norm(O,axis=1).max()),maxFrameCorrectionM=float(np.linalg.norm(np.diff(O,axis=0),axis=1).max()),maxFloorCorrectionM=float(abs(floorOffset).max()),limits='Bounded corrections to real captured walk, endpoint blend only. Actual support/lateral collision and rendered motion required before selection.')
for k,(p,idxs) in footpoints.items():
 m=contacts[k];before=np.linalg.norm(np.diff(p,axis=0),axis=1)[m]/dt;after=np.linalg.norm(np.diff(np.median(X[:,idxs,:2],axis=1),axis=0),axis=1)[m]/dt
 stats[k]=dict(capturedContactIntervals=int(m.sum()),priorMedianSlipMps=float(np.median(before)),correctedMedianSlipMps=float(np.median(after)),priorP90Mps=float(np.quantile(before,.9)),correctedP90Mps=float(np.quantile(after,.9)))
np.savez_compressed(R/'scan-leg-mocap-loop-corrected.npz',vertices=X.astype(np.float32),base=base,faces=D['faces'],rootCorrection=O,rootXY=closedPath,contacts=D['contacts']);(R/'scan-leg-mocap-loop-corrected.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
