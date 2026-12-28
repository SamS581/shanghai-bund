"""Find a genuinely recorded, approximately closed pedestrian walk in the
public 100STYLE Neutral_FW sequence; endpoints and pose continuity measured,
not a fabricated loop. Credit Ian Mason, CC BY 4.0."""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
# Obtain the existing BVH parser without executing its old clip-selection code.
source=Path('quality-pilot-387/prepare_signal_real_walk_clip_2004.py').read_text();scope={};exec(source[:source.index('names,P,Q,dt=parse')],scope);parse=scope['parse'];R=scope['R']
names,P,Q,dt=parse(R/'100STYLE-Neutral_FW.bvh');names2,I,J,di=parse(R/'100STYLE-Neutral_ID.bvh');assert names==names2;lookup={n:i for i,n in enumerate(names)}
root=P[:,0][:,[0,2]];vel=gaussian_filter1d(np.gradient(root,dt,axis=0),8,axis=0);speed=np.linalg.norm(vel,axis=1);heading=vel/np.maximum(speed[:,None],1.e-6);tree=cKDTree(root);legs=[lookup[k]for k in ('LeftHip','LeftKnee','LeftAnkle','LeftToe','RightHip','RightKnee','RightAnkle','RightToe')]
def basis(q):
 r=q[lookup['RightHip']]-q[lookup['LeftHip']];r[1]=0;r/=np.linalg.norm(r);return np.c_[r,np.cross([0,1,0],r),[0,1,0]]
candidates=[]
for i in range(120,len(P)-480,4):
 if not .6<speed[i]<1.7:continue
 for j in tree.query_ball_point(root[i],r=.32):
  if not 360<=j-i<=1200 or j>=len(P)-120:continue
  if heading[i]@heading[j]<.97 or abs(speed[i]-speed[j])>.25:continue
  ss=speed[i:j+1]
  if np.quantile(ss,.05)<.5 or np.max(ss)>1.85:continue
  a=(P[i,legs]-P[i,0])@basis(P[i]);b=(P[j,legs]-P[j,0])@basis(P[j]);pose=float(np.sqrt(np.mean((a-b)**2)));maxPose=float(np.max(np.linalg.norm(a-b,axis=1)))
  if pose>.055 or maxPose>.14:continue
  distance=float(np.linalg.norm(np.diff(root[i:j+1],axis=0),axis=1).sum())
  if distance<5:continue
  # Encourage smaller physically closed path and matched gait phase.
  score=pose*3+float(np.linalg.norm(root[i]-root[j]))*.45+abs(speed[i]-speed[j])*.15+.04*(j-i)/1200;candidates.append((score,i,j,pose,maxPose,distance))
assert candidates,'No qualifying recorded continuous loop'
candidates.sort();top=candidates[:30];_,i,j,pose,maxPose,distance=top[0]
v0=np.linalg.norm(np.gradient(I[:,0],di,axis=0),axis=-1);diff=(I[:,lookup['RightShoulder'],1]-I[:,lookup['RightWrist'],1])+(I[:,lookup['LeftShoulder'],1]-I[:,lookup['LeftWrist'],1]);ok=(v0<.08)&(diff>.70);ids=np.where(ok)[0];ids=ids[(ids>120)&(ids<len(I)-120)];ref=int(ids[len(ids)//2])
# Retarget sample grid at 20 Hz exactly, include last sampled pose. No change
# to source joint angles; correction of any residual closure is later audited.
end=i+3*((j-i)//3);take=P[i:end+1];rt=Q[i:end+1];p0=P[i,0];pe=P[end,0];b0=basis(P[i]);path=(take[:,0]-p0)@b0
stats=dict(source='100STYLE Neutral_FW and Neutral_ID, CC BY 4.0',sourceFPS=1/dt,startFrame=i,endFrame=end,frameCount=len(take),durationS=(end-i)*dt,rootTravelM=distance,rootClosureM=float(np.linalg.norm((pe-p0)[[0,2]])),maxLateralExtentM=float(np.ptp(path[:,0])),maxForwardExtentM=float(np.ptp(path[:,1])),sourceEndpointPoseRMSM=pose,sourceEndpointMaxJointErrorM=maxPose,headingDot=float(heading[i]@heading[end]),idleReferenceFrame=ref,candidateCount=len(candidates),limits='Captured close trajectory candidate, not an accepted loop; exact retarget/ground/continuous seam audits required.')
np.savez_compressed(R/'100STYLE-neutral-loop-clip.npz',names=np.array(names),positions=take,rotations=rt,referencePositions=I[ref],referenceRotations=J[ref],dt=dt);(R/'100STYLE-neutral-loop-clip.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
