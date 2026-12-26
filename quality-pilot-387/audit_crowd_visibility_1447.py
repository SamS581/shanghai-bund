"""Aggregate anonymous torso occupancy with static stereo occlusion gating.
Do not use source person coordinates/identity/individual tracking. Compare
training-camera splits at the same supported route lattice. A source-ray
whose matched static surface is nearer than a candidate torso is an
occlusion, not evidence of an empty promenade. Source semantics and
sparse stereo geometry used only to calibrate anonymous density priors.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');d=p/'wide-edge-crowd-1180';W=np.load(d/'wide-occupancy-1180-private.npz');Z=W['Z'];X=W['X'];Y=W['Y'];inside=W['inside'];G=W['supported'];Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);cv2.setNumThreads(1)
P=np.stack([np.broadcast_to(X[...,None],(*X.shape,3)),Y[...,None]+np.array([.62,1.04,1.50]),np.broadcast_to(Z[:,None,None],(*X.shape,3))],-1)
shape=(*X.shape,3);rawHit=np.zeros((2,*shape),'u2');rawN=np.zeros_like(rawHit);gateHit=np.zeros_like(rawHit);gateN=np.zeros_like(rawHit);gateKnown=np.zeros_like(rawHit);summary=[]
def direction(vi,ui,h,w):
 lon=(ui+.5)/w*2*np.pi;lat=(.5-(vi+.5)/h)*np.pi;return np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1)
for i,q in enumerate(Q):
 C=np.array(q['cameraLocalM']);rows=np.flatnonzero(abs(Z-C[2])<29)
 if len(rows)==0:continue
 D=P[rows]-C;dist=np.linalg.norm(D,axis=-1);r=D@np.asarray(q['rotationCameraToWorld']);ray=r/np.maximum(dist[...,None],1e-7);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape;label=lab[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w];eligible=(dist>4)&(dist<26)&inside[rows,:,None];person=np.isin(label,[11,12]);S=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=S['shape'];vi,ui=np.divmod(S['index'],dw);labels=lab[np.clip(((vi+.5)/dh*h).astype(int),0,h-1),np.clip(((ui+.5)/dw*w).astype(int),0,w-1)];valid=(S['agree']>=2)&(S['depth']>1.0)&(S['depth']<28)&np.isin(labels,[0,1,2,3,4,5,6,7,8,9,10])
 dirs=direction(vi[valid],ui[valid],dh,dw);depths=S['depth'][valid];kind=labels[valid]
 if len(dirs)<20:continue
 # Conservative close angular neighbor, and require multiple independent
 # stereo points; reject depth discontinuity ambiguity.
 dd,nn=cKDTree(dirs).query(ray.reshape(-1,3),k=3,distance_upper_bound=.012,workers=1);finite=np.isfinite(dd);n=np.clip(nn,0,len(depths)-1);d0=np.where(finite,depths[n],np.nan);support=finite.sum(1)>=2;closed=np.where(finite,d0,np.inf).min(1);far=np.where(finite,d0,-np.inf).max(1);coherent=support&(far-closed<.55+closed*.027);near=np.where(coherent,closed,np.inf).reshape(dist.shape);blocked=eligible&(near<dist-np.maximum(.70,dist*.075))&~person
 g=eligible&~blocked;split=int(i%4==0);rawN[split,rows]+=eligible;rawHit[split,rows]+=eligible&person;gateN[split,rows]+=g;gateHit[split,rows]+=g&person;gateKnown[split,rows]+=eligible&coherent.reshape(dist.shape);summary.append({'cameraOrdinal':i,'role':'cameraReserve' if split else 'fit','eligibleAggregateRays':int(eligible.sum()),'occludedAggregateRays':int(blocked.sum()),'stereoConstrainedAggregateRays':int((eligible&coherent.reshape(dist.shape)).sum())})
 if i%24==0:print('1447',i,summary[-1],flush=True)
def smooth(hit,n):
 return gaussian_filter(hit.sum(-1).astype('f4'),(0,2,.65))/np.maximum(gaussian_filter(n.sum(-1).astype('f4'),(0,2,.65)),1)
A=smooth(rawHit,rawN);B=smooth(gateHit,gateN);mask=G&(rawN[0].sum(-1)>=9)&(rawN[1].sum(-1)>=3)&(gateN[0].sum(-1)>=9)&(gateN[1].sum(-1)>=3)
# Both priors tested on the SAME occlusion-aware independent target. Also
# report raw reserve discrepancy, since camera occupancy is not a population.
assert mask.sum()>1000,mask.sum();stats={}
for name,F in [('raw',A[0]),('depthGated',B[0])]:
 stats[name]={'meanAbsoluteGatedReserveCoverageError':float(np.abs(F[mask]-B[1][mask]).mean()),'meanAbsoluteRawReserveCoverageError':float(np.abs(F[mask]-A[1][mask]).mean()),'meanCoverage':float(F[mask].mean())}
out=d/'visibility-1447';out.mkdir(exist_ok=True);np.savez_compressed(out/'aggregate-visibility-1447-private.npz',fitRaw=A[0],fitGated=B[0],reserveRaw=A[1],reserveGated=B[1],comparisonMask=mask)
n=sum(q['eligibleAggregateRays']for q in summary);b=sum(q['occludedAggregateRays']for q in summary);k=sum(q['stereoConstrainedAggregateRays']for q in summary)
rep={'fitCameraCount':sum(q['role']=='fit' for q in summary),'cameraReserveCount':sum(q['role']=='cameraReserve' for q in summary),'comparedGroundSupportedCells':int(mask.sum()),'eligibleAggregateRays':n,'stereoConstrainedAggregateRays':k,'inferredOcclusionAggregateRays':b,'occlusionFraction':b/max(n,1),'scores':stats,'limits':'Anonymous aggregate ground-supported lattice occupancy; approximate static sparse stereo occlusion, no exact people positions/counts, identification, real movement, or actual authored crowd render. Requires separate actual scene placement and novel views.'};(out/'visibility-1447-public.json').write_text(json.dumps(rep,indent=2));(out/'per-camera-aggregate-1447-private.json').write_text(json.dumps(summary,indent=2))
im=Image.new('RGB',(1440,600),'#222');g=ImageDraw.Draw(im)
for j,(name,a) in enumerate([('Raw source fit occupancy',A[0]),('Depth-gated source fit occupancy',B[0]),('Independent depth-gated source reserve',B[1])]):
 c=np.uint8(np.clip(a.T/.5,0,1)*255);color=np.stack([c,(c*.72).astype('u1'),255-c],-1);color[~G.T]=[32,32,32];im.paste(Image.fromarray(color).resize((1440,165),Image.Resampling.NEAREST),(0,j*200+32));g.text((5,j*200+7),name,fill='white')
im.save(out/'source-visibility-1447-private.jpg',quality=93);print(rep,flush=True)
