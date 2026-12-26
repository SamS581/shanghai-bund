"""One licensed HSRD scan body-skeleton pilot with conservative metric
capsule / adjacency skin weights. Qualify 1473 full primary joint rig
first; transfer weights from LOD2 to matched LOD1 by shared surface
nearest neighbors. Subtle inferred torso/arm/head idle motion, legs and
floor kept static. No face landmark inference, no identity mapping,
no claim of a realistic gait or physically rendered animation yet.
"""
import json,numpy as np,math
from pathlib import Path
from scipy.sparse import coo_matrix,diags
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387/assets/hsrd-1438');r=p/'rig-pilot-1472/body-rig-1473';o=p/'rig-pilot-1472/idle-skin-1474';o.mkdir(exist_ok=True);DATA=json.load(open(p/'acquisition-1441-public.json'));J=json.load(open(r/'body-joints-1473-private.json'));Q=json.load(open(r/'body-rig-1473-public.json'));id=next(q['poseId']for q in Q['summary']if q['allPrimaryQualified']);jj=J[id]
def load(lod):
 q=next(x for x in DATA['assets']if x['poseId']==id and x['lod']==lod);d=p/'mesh-1441'/q['path'];V=[];UV=[];F=[];J=[]
 for line in (d/'mesh.obj').open():
  if line.startswith('v '):V.append([float(x)for x in line.split()[1:4]])
  elif line.startswith('vt '):UV.append([float(x)for x in line.split()[1:3]])
  elif line.startswith('f '):
   t=[x.split('/')for x in line.split()[1:]];a=[int(x[0])-1 for x in t];b=[int(x[1])-1 for x in t]
   for k in range(1,len(a)-1):F.append([a[0],a[k],a[k+1]]);J.append([b[0],b[k],b[k+1]])
 V=np.asarray(V,'f4');mn=V.min(0);mx=V.max(0);C=(mn+mx)/2;C[2]=mn[2];V-=C;return V,np.asarray(F,'i4'),np.asarray(UV,'f4'),np.asarray(J,'i4'),q
V,F,UV,UVI,q=load('lod2');H=np.ptp(V[:,2]);J={int(k):np.asarray(v['positionM'],'f4')for k,v in jj.items()};hip=(J[23]+J[24])*.5;shoulder=(J[11]+J[12])*.5;spine=(hip+shoulder)*.5;neck=shoulder+np.array([0,0,.09]);head=neck+np.array([0,0,.11]);headtop=np.array([head[0],head[1],float(H)-.035]);bones=[]
def bone(name,parent,a,b):
 bones.append({'name':name,'parent':parent,'a':np.asarray(a,'f4'),'b':np.asarray(b,'f4')})
bone('pelvis',-1,hip-np.array([0,0,.065]),hip+np.array([0,0,.065]));bone('spine',0,hip,shoulder);bone('neck',1,shoulder,neck);bone('head',2,neck,headtop)
for s,sh,e,w in [('left',11,13,15),('right',12,14,16)]:
 k=len(bones);bone(s+' upper arm',1,J[sh],J[e]);bone(s+' forearm',k,J[e],J[w]);vec=J[w]-J[e];vec/=max(np.linalg.norm(vec),1e-8);bone(s+' hand',k+1,J[w],J[w]+vec*.115)
for s,h,k,a,heel,toe in [('left',23,25,27,29,31),('right',24,26,28,30,32)]:
 j=len(bones);bone(s+' thigh',0,J[h],J[k]);bone(s+' shin',j,J[k],J[a]);bone(s+' foot',j+1,J[a],J[toe] if toe in J else J[a]+np.array([0,.13,-.04]))
names=[b['name']for b in bones];D=[]
for b in bones:
 a=b['a'];v=b['b']-a;t=np.clip((V-a)@v/max(v@v,1e-8),0,1);d=np.linalg.norm(V-(a+t[:,None]*v),axis=1);D.append(d)
D=np.stack(D,1);lat=J[11]-J[12];lat/=np.linalg.norm(lat);lx=(V-shoulder)@lat;Z=V[:,2]
# Limit upper limb influence to corresponding side when away from
# torso midline; hands near hips retain their nearest limb. Head rigid,
# floor/leg region isolated from moving torso and arms.
for j,b in enumerate(bones):
 n=b['name']
 if 'left 'in n:
  D[:,j]+=np.maximum(-lx-.025,0)*1.8
 if 'right 'in n:
  D[:,j]+=np.maximum(lx-.025,0)*1.8
 if any(k in n for k in ('arm','hand')):
  D[:,j]+=(Z>shoulder[2]+.075)*.7
 if n in ('neck','head'):D[:,j]+=(Z<shoulder[2]-.05)*.8
 if any(k in n for k in ('thigh','shin','foot')):D[:,j]+=(Z>hip[2]+.10)*.7
 # Ribcage and spine center inside body: skin surface farther than
 # skinny limb capsule, so mild distance bias keeps torso attached.
 if n=='spine':D[:,j]*=.83
if np.any(Z<hip[2]-.20):
 for j,b in enumerate(bones):
  if b['name']in ('spine','neck','head')or any(z in b['name']for z in ('arm','hand')):D[:,j]+=(Z<hip[2]-.20)*1.2
# Soft assignment nearest 3 capsules; mesh graph smoothing avoids hard
# discontinuities without changing original scan geometry at rest.
W0=np.exp(-(D-D.min(1)[:,None])/.045);idx=np.argsort(W0,axis=1)[:,-3:];keep=np.zeros_like(W0,dtype=bool);np.put_along_axis(keep,idx,True,axis=1);W=np.where(keep,W0,0);W/=W.sum(1)[:,None]
edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=0),axis=1),axis=0);ii=np.r_[edges[:,0],edges[:,1]];jj0=np.r_[edges[:,1],edges[:,0]];v=np.ones(len(ii),'f4');A=coo_matrix((v,(ii,jj0)),shape=(len(V),len(V))).tocsr();degree=np.asarray(A.sum(1)).ravel();smooth=diags(1/np.maximum(degree,1))@A
for _ in range(7):W=.67*W+.33*(smooth@W);W/=np.maximum(W.sum(1)[:,None],1e-7)
# Protect actual head geometry rigidly; keep torso movement from feet.
headMask=Z>neck[2]+.025;W[headMask]=0;W[headMask,names.index('head')]=1.
low=Z<hip[2]-.20;moving=[i for i,n in enumerate(names)if n in ('spine','neck','head')or any(k in n for k in ('arm','hand'))];W[np.ix_(low,moving)]=0
W/=np.maximum(W.sum(1)[:,None],1e-7);assert np.allclose(W.sum(1),1,atol=1e-5)
# Exact LOD pair local centering check; use robust four-neighbor geometry
# transfer (LOD1 same actual scan pose) rather than inferred independent body.
V1,F1,UV1,J1,q1=load('lod1');d,ix=cKDTree(V).query(V1,k=4,workers=1);a=1/np.maximum(d,.002)**2;a/=a.sum(1)[:,None];W1=np.einsum('ij,ijk->ik',a,W[ix]).astype('f4');W1/=np.maximum(W1.sum(1)[:,None],1e-7)
assert np.allclose(W1.sum(1),1,atol=1e-5);assert np.median(d[:,0])<.035,(np.median(d[:,0]),id)
def rot(axis,deg):
 return Rotation.from_rotvec(np.asarray(axis)*math.radians(deg)).as_matrix()
def transforms(t):
 # Subtle two-second weight-neutral idle, not a gait. Upper body
 # rotates around actual reconstructed rest pivots, feet fixed.
 ph=2*np.pi*t/2.;a=math.sin(ph);c=math.sin(ph+.45);rots={}
 rots['spine']=rot([0,0,1],3.0*a)@rot([1,0,0],1.0*c);rots['neck']=rot([0,0,1],3.0*a);rots['head']=rot([0,0,1],6.0*c)
 for side,sgn in [('left',1),('right',-1)]:
  rots[side+' upper arm']=rot([1,0,0],sgn*4.5*a)@rot([0,0,1],sgn*2.*c)
  rots[side+' forearm']=rot([1,0,0],sgn*3.*c)
 T=[]
 for bone in bones:
  x=bone['a'];R=rots.get(bone['name'],np.eye(3));m=np.eye(4);m[:3,:3]=R;m[:3,3]=x-R@x
  if bone['parent']>=0:m=T[bone['parent']]@m
  T.append(m)
 return np.array(T)
def deform(V,W,M):
 P=np.c_[V,np.ones(len(V))];# Blend rigid affine bone matrices only.
 T=np.einsum('ij,jkl->ikl',W,M);return np.einsum('ikl,il->ik',T,P)[:,:3].astype('f4')
ts=[0.,.5,1.,1.5,2.];# Exact rest separate from idle t=0, which may have
# a tiny phase offset. Validate mathematical periodic closure.
original=V.copy();rest=deform(V,W,np.repeat(np.eye(4)[None],len(bones),axis=0));baseLen=np.linalg.norm(V[edges[:,0]]-V[edges[:,1]],axis=1);valid=baseLen>1e-4;motion=[];frames=[]
for t in ts:
 M=transforms(t);A=deform(V,W,M);B=deform(V1,W1,M);frames.append(B);new=np.linalg.norm(A[edges[:,0]]-A[edges[:,1]],axis=1);rat=new[valid]/baseLen[valid];low1=V1[:,2]<.08;motion.append({'timeS':t,'medianVertexDisplacementM':float(np.median(np.linalg.norm(B-V1,axis=1))),'maxVertexDisplacementM':float(np.max(np.linalg.norm(B-V1,axis=1))),'medianEdgeStretchRatioLOD2':float(np.median(rat)),'p01P99EdgeStretchLOD2':np.quantile(rat,[.01,.99]).tolist(),'maxGroundFootVertexDisplacementM':float(np.max(np.linalg.norm(B[low1]-V1[low1],axis=1)))})
closure=float(np.sqrt(np.mean((frames[0]-frames[-1])**2)));qual=bool(max(r['p01P99EdgeStretchLOD2'][1]for r in motion)<1.22 and min(r['p01P99EdgeStretchLOD2'][0]for r in motion)>.80 and max(r['maxGroundFootVertexDisplacementM']for r in motion)<.008 and np.allclose(rest,V,atol=2e-6) and closure<1e-5)
np.savez_compressed(o/'idle-clothed-scan-1474-private.npz',sourcePositionsLOD1=V1,F=F1,UV=UV1,UVIndices=J1,weights=W1.astype('f4'),phasePositions=np.array(frames,'f4'),times=np.array(ts,'f4'),restJoints=np.array([[b['a'],b['b']]for b in bones]),parent=np.array([b['parent']for b in bones]),sourcePositionsLOD2=V,weightsLOD2=W)
rep={'poseId':id,'sourceLOD1VertexCount':len(V1),'sourceLOD1FaceCount':len(F1),'bones':names,'LOD2VertexCount':len(V),'medianNearestLODGeometryDistanceM':float(np.median(d[:,0])),'p95NearestLODGeometryDistanceM':float(np.quantile(d[:,0],.95)),'exactRestIdentityMaxM':float(np.max(abs(rest-V))),'loopClosureRMSErrorM':closure,'phases':motion,'qualifiedPrimitiveDeformation':qual,'source':'HSRD-100 CC BY 4.0','sourceTexturePath':q1['path']+'/diffuse.jpg','limits':'Inferred body rig and conservative capsule/adjacency weights on a licensed static scan. Mild two-second idle, no gait or actual person motion, feet held still, head rigid, no facial landmark fit. Numerical geometry checks are not actual rendered quality; physical preview and visual inspection required before integration.'};(o/'idle-skin-1474-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
