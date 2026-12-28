"""Extract a straight walking segment from actual 100STYLE mocap (CC BY 4.0).
Credit: The 100STYLE Dataset – Ian Mason; Mason, Starke & Komura, 2022,
https://www.ianxmason.com/100style/. Original BVH files: Neutral_FW and
Neutral_ID. No source scan retarget claim yet."""
import re,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors')
def parse(path):
 header,motion=path.read_text().split('MOTION',1);tok=re.findall(r'[^\s{}]+|[{}]',header);joints=[];i=1
 def read(parent):
  nonlocal i
  typ,name=tok[i:i+2];i+=2;assert typ in ('ROOT','JOINT');assert tok[i]=='{';i+=1
  offset=None;channels=[];idx=len(joints);joints.append(None)
  while tok[i]!='}':
   key=tok[i];i+=1
   if key=='OFFSET':offset=list(map(float,tok[i:i+3]));i+=3
   elif key=='CHANNELS':n=int(tok[i]);i+=1;channels=tok[i:i+n];i+=n
   elif key=='JOINT':i-=1;read(idx)
   elif key=='End':
    assert tok[i:i+3]==['Site','{','OFFSET'];i+=6;assert tok[i]=='}';i+=1
   else:raise ValueError(key)
  i+=1;joints[idx]=(name,parent,np.array(offset),channels)
 read(-1)
 lines=motion.strip().splitlines();frames=int(lines[0].split(':')[1]);dt=float(lines[1].split(':')[1]);v=np.loadtxt(lines[2:]);assert len(v)==frames
 pos=np.zeros((frames,len(joints),3));rot=np.zeros((frames,len(joints),3,3));offset=0
 for k,(name,parent,local,ch) in enumerate(joints):
  x=v[:,offset:offset+len(ch)];offset+=len(ch);t=np.repeat(local[None,:],frames,axis=0);rcols=[];order=''
  for j,key in enumerate(ch):
   axis=key[0];axisidx='XYZ'.index(axis)
   if 'position'in key:t[:,axisidx]+=x[:,j]
   elif 'rotation'in key:order+=axis;rcols.append(x[:,j])
  localrot=Rotation.from_euler(order,np.stack(rcols,axis=-1),degrees=True).as_matrix()if rcols else np.repeat(np.eye(3)[None],frames,axis=0)
  if parent<0:pos[:,k]=t;rot[:,k]=localrot
  else:pos[:,k]=pos[:,parent]+np.einsum('tij,tj->ti',rot[:,parent],t);rot[:,k]=rot[:,parent]@localrot
 assert offset==v.shape[1];return [q[0]for q in joints],pos/100,rot,dt
names,P,Q,dt=parse(R/'100STYLE-Neutral_FW.bvh');names2,I,J,di=parse(R/'100STYLE-Neutral_ID.bvh');assert names==names2 and abs(dt-di)<1.e-6;lookup={n:i for i,n in enumerate(names)}
root=P[:,0][:,[0,2]];vel=gaussian_filter1d(np.gradient(root,dt,axis=0),8,axis=0);speed=np.linalg.norm(vel,axis=1);heading=vel/np.maximum(speed[:,None],1.e-6);W=144;candidates=[]
for k in range(120,len(P)-W-120,5):
 s=speed[k:k+W];hd=heading[k:k+W];mean=hd.mean(0);consistency=np.linalg.norm(mean)
 if np.min(s)<.75 or np.max(s)>1.65 or consistency<.98:continue
 # Exclude first/last T poses and motion with stationary arms extended.
 arm=np.linalg.norm(P[k:k+W,lookup['RightWrist']][:,[0,2]]-P[k:k+W,lookup['RightShoulder']][:,[0,2]],axis=1)
 if np.median(arm)>.45:continue
 score=np.std(s)+4*(1-consistency)+.08*abs(np.mean(s)-1.2);candidates.append((score,k))
assert candidates,'No qualifying straight segment';_,start=min(candidates)
# Select standing reference from actual neutral idle data, both wrists below shoulders.
v0=np.linalg.norm(np.gradient(I[:,0],di,axis=0),axis=-1);diff=(I[:,lookup['RightShoulder'],1]-I[:,lookup['RightWrist'],1])+(I[:,lookup['LeftShoulder'],1]-I[:,lookup['LeftWrist'],1]);ok=(v0<.08)&(diff>.70);ids=np.where(ok)[0];ids=ids[(ids>120)&(ids<len(I)-120)];assert len(ids)>0;ref=int(ids[len(ids)//2])
take=P[start:start+W];rt=Q[start:start+W];distance=float(np.linalg.norm(take[-1,0,[0,2]]-take[0,0,[0,2]]));stats={'source':'100STYLE Neutral_FW and Neutral_ID, CC BY 4.0','sourceFPS':1/dt,'startFrame':start,'endFrame':start+W-1,'frameCount':W,'durationS':(W-1)*dt,'rootDistanceM':distance,'medianSpeedMps':float(np.median(speed[start:start+W])),'headingConsistency':float(np.linalg.norm(heading[start:start+W].mean(0))),'idleReferenceFrame':ref,'jointCount':len(names)}
np.savez_compressed(R/'100STYLE-neutral-straight-clip.npz',names=np.array(names),positions=take,rotations=rt,referencePositions=I[ref],referenceRotations=J[ref],dt=dt);(R/'100STYLE-neutral-straight-clip.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
