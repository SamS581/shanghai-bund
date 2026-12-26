"""Extract an actual CMU recorded walking clip (subject 91 trial 02, BVH
conversion by B Hahne). FK follows ordered BVH channels. Scale is derived
from target scan leg length, not asserted as original capture units.
Keep raw motion in private recovery; integrated use permitted by source,
not resale of raw/converted motion data. Do not link motion actor to scan.
"""
import json, numpy as np, re, math, hashlib
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387/assets/cmu-mocap-1486')
r=Path('quality-pilot-387/assets/hsrd-1438/rig-pilot-1472/idle-skin-1474')
f=p/'91_02.bvh';s=f.read_text();head,motion=s.split('MOTION');names=[];parents=[];offset=[];channels=[];stack=[];pending=None;cur=-1
for line in head.splitlines():
 a=line.strip().split()
 if not a:continue
 if a[0] in ('ROOT','JOINT'):
  pending=len(names);names.append(a[1]);parents.append(stack[-1] if stack else -1);offset.append(None);channels.append([]);cur=pending
 elif a[0]=='End':pending=-1
 elif a[0]=='{':stack.append(pending);pending=None
 elif a[0]=='}':stack.pop()
 elif a[0]=='OFFSET' and stack[-1]>=0:offset[stack[-1]]=[float(x) for x in a[1:]]
 elif a[0]=='CHANNELS' and stack[-1]>=0:channels[stack[-1]]=a[2:]
lines=motion.strip().splitlines();count=int(lines[0].split(':')[1]);dt=float(lines[1].split(':')[1]);frames=np.array([[float(x) for x in l.split()]for l in lines[2:]],'f8');assert frames.shape==(count,sum(len(c) for c in channels))
# First BVH frame is an inserted conversion T-pose, exclude from motion.
pos=np.empty((count,len(names),3));rot=np.empty((count,len(names),3,3));col=0
for j,C in enumerate(channels):
 a=frames[:,col:col+len(C)];col+=len(C);t=np.broadcast_to(offset[j],(count,3)).copy();ix=[i for i,c in enumerate(C) if c.endswith('position')]
 for i in ix:t[:, 'XYZ'.index(C[i][0])]+=a[:,i]
 ix=[i for i,c in enumerate(C) if c.endswith('rotation')];R=Rotation.from_euler(''.join(C[i][0] for i in ix),a[:,ix],degrees=True).as_matrix()
 pa=parents[j]
 if pa<0:pos[:,j]=t;rot[:,j]=R
 else:pos[:,j]=pos[:,pa]+np.einsum('nij,nj->ni',rot[:,pa],t);rot[:,j]=rot[:,pa]@R
idx={n:i for i,n in enumerate(names)};j=lambda n:pos[:,idx[n]]
target=np.load(r/'idle-clothed-scan-1474-private.npz')['restJoints'];targetLen=np.mean([np.linalg.norm(target[i,1]-target[i,0])+np.linalg.norm(target[i+1,1]-target[i+1,0])for i in (10,13)])
lengths=[]
for side in ('Left','Right'):
 lengths.append(np.linalg.norm(offset[idx[side+'Leg']])+np.linalg.norm(offset[idx[side+'Foot']]))
scale=float(targetLen/np.mean(lengths));P=pos*scale;root=P[:,idx['Hips']];P=P[1:];root=root[1:];rot=rot[1:];n=len(P);T=np.arange(n)*dt
# Root trajectory is in BVH Y-up frame. Estimate actual horizontal path
# direction (X,Z) and stance using ankle/toe velocity relative to world.
rootXZ=root[:,[0,2]];vel=np.gradient(gaussian_filter1d(rootXZ,6,axis=0),dt,axis=0);speed=np.linalg.norm(vel,axis=1)
foot=np.stack([P[:,idx['LeftFoot']],P[:,idx['RightFoot']]],1);toe=np.stack([P[:,idx['LeftToeBase']],P[:,idx['RightToeBase']]],1)
fv=np.linalg.norm(np.gradient(gaussian_filter1d(foot,3,axis=0),dt,axis=0),axis=2);tv=np.linalg.norm(np.gradient(gaussian_filter1d(toe,3,axis=0),dt,axis=0),axis=2);ground=float(np.quantile(toe[:,:,1],.08));contact=(np.minimum(fv,tv)<.28)&(np.minimum(foot[:,:,1],toe[:,:,1])<ground+.085)
# Find same-foot recurrent stance onset pairs in moving straight segments.
# Contact from kinematics, no force plate. Use root-facing estimated
# path heading and pose closure, not source photo holdouts.
candidates=[]
for side in range(2):
 c=contact[:,side];on=np.flatnonzero(~c[:-1]&c[1:])+1
 for a,b in zip(on,on[1:]):
  if not .65<(b-a)*dt<1.8:continue
  if a<35 or b+35>=n:continue
  d=rootXZ[b]-rootXZ[a];dist=np.linalg.norm(d);ifwd=d/max(dist,1e-8)
  proj=(rootXZ[a:b+1]-rootXZ[a])@ifwd;perp=(rootXZ[a:b+1]-rootXZ[a])@np.array([-ifwd[1],ifwd[0]])
  if dist<.35 or np.mean(speed[a:b+1])<.4:continue
  shape=P[a:b+1]-root[a:b+1,None];closure=float(np.sqrt(np.mean((shape[-1]-shape[0])**2)));yaw=np.arctan2(vel[a:b+1,0],vel[a:b+1,1]);turn=float(np.max(np.abs(np.angle(np.exp(1j*(yaw-np.arctan2(ifwd[0],ifwd[1])))))))
  if np.max(abs(perp))>.12 or turn>.7:continue
  rows={'startFrame':int(a+1),'endFrame':int(b+1),'durationS':(b-a)*dt,'rootDistanceM':float(dist),'targetScaledMeanSpeedMPerS':float(dist/((b-a)*dt)),'straightnessMaxM':float(np.max(abs(perp))),'maxDirectionDeviationRad':turn,'poseClosureRMSEM':closure,'contactFractionEach':list(np.mean(contact[a:b+1],axis=0)),'startSide':side,'directionXZ':ifwd.tolist()}
  candidates.append(rows)
candidates.sort(key=lambda q:(q['poseClosureRMSEM']+.4*q['straightnessMaxM']))
assert candidates,'No recurring straight contact cycle'
best=candidates[0];a=best['startFrame']-1;b=best['endFrame']-1
# Retarget next step: capture joints and contact in selected epoch only
# (still private source motion data). Root-displacement and original
# rotations preserved; do not declare loop natural without tests.
np.savez_compressed(p/'cmu-walk-1486-private.npz',names=np.array(names),parent=np.array(parents),positions=P[a:b+1].astype('f4'),rotations=rot[a:b+1].astype('f4'),root=root[a:b+1].astype('f4'),contacts=contact[a:b+1],time=np.arange(b-a+1,dtype='f4')*dt,direction=np.array(best['directionXZ']),groundY=ground,scaleToTargetLeg=scale)
rep={'sourceDataset':'CMU Graphics Lab Motion Capture Database (NSF EIA-0196217)','sourceOfficial':'https://mocap.cs.cmu.edu/','sourceTrial':'https://mocap.cs.cmu.edu/search.php?subjectnumber=91','conversion':'B. Hahne, 2010 MotionBuilder BVH conversion; mirror https://github.com/una-dinosauria/cmu-mocap','file':'data/091/91_02.bvh','sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'sourceFramesIncludingTPose':count,'sourceFPS':1/dt,'sourceSkeletonJoints':len(names),'targetScanScaleMPerBVHUnit':scale,'candidateCount':len(candidates),'selectedCycle':best,'limits':'Real recorded mocap joint data, converted BVH. Root coordinates scaled to target scan leg length, not original actor metric dimensions. Contact inferred from ankle/toe kinematics, no exact force/foot contact measurement. No retargeted render yet. Actor and scan subject unrelated. License allows included product use; not resale of raw or merely converted motion.'}
(p/'cmu-walk-1486-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
