"""Experimental real-mocap leg motion on a rights-verified static clothing scan.
HumanScanRepository HSRD-100 (Digital Reality Lab), CC BY 4.0, scan
HSR0015-Body-015. The 100STYLE Dataset – Ian Mason, CC BY 4.0.
Only a diagnostic LBS retarget; hands/phone/jacket remain in source pose.
No claim of selected natural walk until actual renders and foot tests."""
from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors');src=R/'HSR0015-Body-015_LOD2.obj'
V=np.array([list(map(float,x.split()[1:4]))for x in src.open()if x.startswith('v ')]);faces=np.array([[int(t.split('/')[0])-1 for t in x.split()[1:4]]for x in src.open()if x.startswith('f ')]);lo=V.min(0);h=np.ptp(V[:,2]);xc=np.median(V[(V[:,2]>.77)&(V[:,2]<.92),0]);zc=V[:,2]
assert 1.55<h<1.90
# Source scan is upright, front +Y. Estimate target joints from actual
# separated leg cross-sections, avoiding personal labels.
def slice_center(side,z):
 a=V[(abs(zc-z)<.035)&((V[:,0]-xc)*side>0)];assert len(a)>10
 return np.r_[np.median(a[:,:2],0),z]
rest={};hipz=.80;kneez=.46;anklez=.135;toez=.045;pelvis=np.array([xc,np.median(V[(zc>.77)&(zc<.92),1]),hipz])
for side,label in [(1,'Right'),(-1,'Left')]:
 hip=slice_center(side,hipz);hip[0]=xc+side*.105;hip[1]=pelvis[1]
 knee=slice_center(side,kneez);ankle=slice_center(side,anklez)
 foot=V[(zc<.09)&((V[:,0]-xc)*side>0)];toe=np.r_[np.median(foot[foot[:,1]>np.quantile(foot[:,1],.72),:2],0),toez]
 rest[label]=np.array([hip,knee,ankle,toe])
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
def rotate(a,b):
 # shortest orientation-preserving 3D rotation from source direction to target
 a=unit(a);b=unit(b);v=np.cross(a,b);n=np.linalg.norm(v);d=float(np.clip(a@b,-1,1))
 if n<1e-8:return np.eye(3)
 return Rotation.from_rotvec(v/n*np.arctan2(n,d)).as_matrix()
def smooth(a,b,z):
 t=np.clip((z-a)/(b-a),0,1);return t*t*(3-2*t)
# Weight blend near hips/knees/ankles; foot retains its original rigid shoe.
legTotal=1-smooth(.70,.86,zc);foot=(1-smooth(.10,.20,zc))*legTotal;thigh=smooth(.385,.53,zc)*legTotal;shin=legTotal-foot-thigh;shin=np.maximum(shin,0)
weights=[1-legTotal];names=['Pelvis']
for side,label in [(1,'Right'),(-1,'Left')]:
 sidew=((V[:,0]-xc)*side>=0).astype(float);sidew=1-sidew if side==-1 and False else sidew
 if side==-1:sidew=(V[:,0]<xc).astype(float)
 weights.extend([sidew*thigh,sidew*shin,sidew*foot]);names.extend([label+'Thigh',label+'Shin',label+'Foot'])
W=np.stack(weights,axis=-1);W/=W.sum(-1,keepdims=True);assert np.max(abs(W.sum(-1)-1))<1e-6
D=np.load(R/'100STYLE-neutral-loop-clip.npz');J=list(D['names']);P=D['positions'];ref=D['referencePositions'];root=J.index('Hips')
def body_basis(q):
 right=q[J.index('RightHip')]-q[J.index('LeftHip')];right[1]=0;right=unit(right);up=np.array([0,1,0]);forward=np.cross(up,right)
 return np.column_stack([right,forward,up])
B0=body_basis(ref);baseRef=(ref-ref[root])@B0;Bstart=body_basis(P[0]);positions=[];contacts=[];edge=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]);edge=np.unique(np.sort(edge,axis=1),axis=0);elen=np.linalg.norm(V[edge[:,0]]-V[edge[:,1]],axis=1);valid=elen>1.e-5;stretch=[]
for i in range(0,len(P),3):
 q=P[i];B=body_basis(q);src=(q-q[root])@B;move=(q[root]-P[0,root])@Bstart;movexy=np.array([move[0],move[1],0])
 # Upper body follows root travel and small body yaw, remains scan pose.
 yaw=-np.arctan2(B[:,1]@Bstart[:,0],B[:,1]@Bstart[:,1]);bodyR=Rotation.from_euler('z',yaw*np.rad2deg(1),degrees=True).as_matrix();A=(V-pelvis)@bodyR.T+pelvis
 parts=[A]
 for label in ('Right','Left'):
  Rj=rest[label];cur=np.array([Rj[0]])
  for seg,(joint0,joint1)in enumerate(zip([label+'Hip',label+'Knee',label+'Ankle'],[label+'Knee',label+'Ankle',label+'Toe'])):
   a=baseRef[J.index(joint1)]-baseRef[J.index(joint0)];b=src[J.index(joint1)]-src[J.index(joint0)]
   v=Rj[seg+1]-Rj[seg];desired=rotate(a,b)@v
   cur=np.r_[cur,(cur[-1]+desired)[None]]
  for k in range(3):
   Rb=rotate(Rj[k+1]-Rj[k],cur[k+1]-cur[k]);part=(V-Rj[k])@Rb.T+cur[k];part=(part-pelvis)@bodyR.T+pelvis
   parts.append(part)
 X=(np.stack(parts,axis=1)*W[...,None]).sum(1)
 # Ensure at least one actual shoe sole contacts local ground; other foot
 # elevation is retained. Root travel is the real captured displacement.
 ground=float(X[:,2].min());X[:,2]-=ground;X+=movexy
 pos=np.linalg.norm(X[edge[:,0]]-X[edge[:,1]],axis=1);ratio=pos[valid]/elen[valid];stretch.append([float(np.quantile(ratio,.01)),float(np.quantile(ratio,.99)),float(((ratio<.65)|(ratio>1.5)).mean())])
 contacts.append([float(X[(zc<.09)&(V[:,0]<xc),2].min()),float(X[(zc<.09)&(V[:,0]>=xc),2].min())]);positions.append(X)
positions=np.array(positions,dtype=np.float32);stretch=np.array(stretch);out=dict(frames=len(positions),sourceStep=3,originalVertices=len(V),edgeStretchWorstQuantile99=float(stretch[:,1].max()),edgeCompressionWorstQuantile01=float(stretch[:,0].min()),maxExtremeEdgeFraction=float(stretch[:,2].max()),minimumShoeHeightPerFrameMax=float(np.max(np.min(contacts,axis=1))),rootTravelM=float(np.linalg.norm(P[-1,0]-P[0,0])),limits='Diagnostic leg-only scan retarget; assess skin deformation, interpenetration, foot sliding, source arm pose and loop before selection.')
np.savez_compressed(R/'scan-leg-mocap-loop-pilot.npz',vertices=positions,base=V,weights=W,faces=faces,contacts=np.array(contacts));(R/'scan-leg-mocap-loop-pilot.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
