"""Sparse multi-photo static scene geometry along extended west
camera network, from calibrated SIFT pair rays and semantic labels.
Keep only multi-reference voxel support; not dense stereo or survey.
Reject dynamic/sky/unknown, report near surface coverage and semantic
class disagreement. Whole-photo appearance reserves never read."""
import cv2,numpy as np,json
from pathlib import Path
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-static-1585';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));r=np.load(S/'west-full-observations-1559-private.npz');v=np.load(S/'west-full-corrected-1559-private.npz');C=v['C'];R=v['R'];I=r['I'];J=r['J'];A=r['A'];B=r['B'];files={f.stem:f for folder in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in folder.glob('*.jpg')}
# Triangulate closest rays using corrected candidate positions.
a=np.einsum('nij,nj->ni',R[I],A);b=np.einsum('nij,nj->ni',R[J],B);d=C[J]-C[I];ab=(a*b).sum(1);x=(a*d).sum(1);y=(b*d).sum(1);den=np.maximum(1-ab**2,1e-9);ta=(x-ab*y)/den;tb=(ab*x-y)/den;pa=C[I]+ta[:,None]*a;pb=C[J]+tb[:,None]*b;xyz=(pa+pb)*.5;gap=np.linalg.norm(pa-pb,axis=1);ok=(den>.00018)&(ta>3)&(tb>3)&(ta<120)&(tb<120)&(gap<np.maximum(.15,.012*np.minimum(ta,tb)))&(xyz[:,1]>-5)&(xyz[:,1]<65)
# Sample semantic labels and source RGB; actual whole heldout photos
# not included. Different vegetation/wall/fence class mistakes excluded.
def px(ray,W,H):
 u=np.mod(np.arctan2(ray[:,0],-ray[:,2]),2*np.pi)*W/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(ray[:,1],-1,1))/np.pi)*H-.5
 return np.mod(np.rint(u).astype(int),W),np.clip(np.rint(v).astype(int),0,H-1)
LA=np.full(len(I),255,'u1');LB=LA.copy();CA=np.zeros((len(I),3),'f4');CB=CA.copy()
for i,c in enumerate(cam):
 ids=np.flatnonzero(ok&(I==i));jds=np.flatnonzero(ok&(J==i))
 if not len(ids) and not len(jds):continue
 la=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);st=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);im=cv2.imread(str(files[c['id']]),cv2.IMREAD_REDUCED_COLOR_2)
 if la is None or st is None or im is None:continue
 for ids0,ray,L,RGB in [(ids,A,LA,CA),(jds,B,LB,CB)]:
  if not len(ids0):continue
  xx,yy=px(ray[ids0],la.shape[1],la.shape[0]);L[ids0]=np.where(st[yy,xx]>0,la[yy,xx],255);xx,yy=px(ray[ids0],im.shape[1],im.shape[0]);RGB[ids0]=im[yy,xx,::-1]/255.
static=(LA>=2)&(LA<=9)&(LB>=2)&(LB<=9);ag=(LA==LB)|((LA>=3)&(LA<=5)&(LB>=3)&(LB<=5))|((LA==8)&(LB==9))|((LA==9)&(LB==8));colerr=np.abs(CA-CB).mean(1);sel=ok&static&ag&(colerr<.20);P0=xyz[sel];rgb=(CA[sel]+CB[sel])*.5;label=LA[sel];cam0=I[sel];cam1=J[sel];gap0=gap[sel];weights=1/np.maximum(gap0,.035);key=np.c_[np.floor(P0/.40).astype('i4'),label];u,iv,count=np.unique(key,return_inverse=True,return_counts=True,axis=0);pair=np.unique(np.r_[np.c_[iv,cam0],np.c_[iv,cam1]],axis=0);support=np.bincount(pair[:,0],minlength=len(u));weight=np.bincount(iv,weights=weights);Q=np.stack([np.bincount(iv,weights=P0[:,i]*weights)for i in range(3)],1)/weight[:,None];rgb0=np.stack([np.bincount(iv,weights=rgb[:,i]*weights)for i in range(3)],1)/weight[:,None];good=(support>=3)&(count>=2)
g=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');from scipy.spatial import cKDTree;path=g['cameraPath'];dist,k=cKDTree(path).query(Q[:,[0,2]]);height=np.interp(g['cameraStation'][k],g['station'],g['smoothedY']);rel=Q[:,1]-height;good&=(rel>-.15)&(rel<45);np.savez_compressed(D/'west-track-static-1585-private.npz',xyz=Q[good],rgb=rgb0[good],label=u[good,3],counts=count[good],cameraSupport=support[good],heightAboveCandidateGround=rel[good],horizontalPathDistance=dist[good])
counts={int(i):int(np.sum(good&(u[:,3]==i)))for i in np.unique(u[:,3])};rep={'pairObservations':len(I),'geometricCandidates':int(ok.sum()),'semanticStaticColorAgreedPairs':int(sel.sum()),'fusedVoxelsThreeCameraAndTwoPairSupport':int(good.sum()),'nearPath15m':int((good&(dist<15)).sum()),'nearVegetation':int((good&(dist<15)&((u[:,3]==8)|(u[:,3]==9))).sum()),'semanticClassCounts':counts,'limits':'Sparse matched feature pairs fused in 0.40m voxels requiring three distinct camera references, at least two pairs, static class and color agreement. Pose, labels and depth uncertainty; not complete surface, no exact rail or collision claim.'};(D/'west-static-tracks-1585-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
