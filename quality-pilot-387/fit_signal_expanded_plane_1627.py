"""Independent low-resolution multi-view test of a physically plausible
lower Signal Tower plaza plane extending beyond the 45.5m² source-fit
hull. Train only, two disjoint camera groups. No navigation or surveyed
height claims outside the measured support. Preserve source derivatives
privately and decline unsupported geometry."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import json,numpy as np,warnings
from pathlib import Path
from PIL import Image,ImageOps
from scipy.ndimage import map_coordinates,binary_erosion
from scipy.spatial import Delaunay,cKDTree
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
P=Path(__file__).resolve().parent/'journey-expansion-1493';O=P/'signal-expanded-plane-1627';O.mkdir(exist_ok=True)
A=np.load(P/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(P/'west-full-feature-refine-1559/camera-list-1559-private.json'));files={f.stem:f for fo in [P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')}
grade=json.load(open(P/'signal-local-grade-candidate/local-grade-geometry-v1-public.json'));center=np.array(grade['gradePlaneCenterXYZ']);coef=np.array(grade['gradePlaneXZSlopeIntercept']);hull=np.array(grade['hullXZ']);tri=Delaunay(hull)
path=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz')['cameraPath'];kd=cKDTree(path)
gA=[60,62,64,66,68,70,72];gB=[61,63,65,67,69,71,73];reserve=[58,74];indices=gA+gB+reserve
images={};masks={}
for i in indices:
 im=Image.open(files[cam[i]['id']]).convert('RGB');im=ImageOps.exif_transpose(im);im=im.resize((3072,1536),Image.Resampling.LANCZOS);images[i]=np.asarray(im,dtype='u1')
 lab=np.array(Image.open(P/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));st=np.array(Image.open(P/'west-full-masks-1564'/f'camera-{i:02d}-static.png'))>0;masks[i]=binary_erosion(((lab==0)|(lab==1)|(lab==9))&st,structure=np.ones((3,3)),border_value=0)
def yy(xz):return coef[0]*(xz[...,0]-center[0])+coef[1]*(xz[...,1]-center[2])+coef[2]
def project(q,c,r,h,w):
 v=(q-c)@r;dr=np.linalg.norm(v,axis=-1);mx=np.mod(np.arctan2(v[...,0],-v[...,2]),2*np.pi)*w/(2*np.pi)-.5;my=(.5-np.arcsin(np.clip(v[...,1]/dr,-1,1))/np.pi)*h-.5;return mx,my
def sample(q,i,allowed):
 im=images[i];h,w=im.shape[:2];mx,my=project(q,C[i],R[i],h,w);mask=masks[i];mh,mw=mask.shape;ux,uy=project(q,C[i],R[i],mh,mw);valid=allowed&(map_coordinates(mask.astype('u1'),[uy,ux],order=0,mode='grid-wrap')>0)
 rgb=np.stack([map_coordinates(im[...,k].astype('f4'),[my,mx],order=1,mode='grid-wrap')for k in range(3)],-1)/255.;rgb[~valid]=np.nan;return rgb
def agg(q,ids,allowed):
 S=np.array([sample(q,i,allowed)for i in ids],dtype='f4');med=np.nanmedian(S,axis=0);err=np.mean(abs(S-med[None]),axis=-1);valid=err<.085;cnt=valid.sum(0);avg=np.nansum(np.where(valid,err,np.nan),axis=0)/np.maximum(1,cnt);ix=np.where(valid,err,999.).argmin(0);sharp=np.take_along_axis(S,ix[None,...,None],axis=0)[0];return med,sharp,cnt,avg
def evaluate(Q,allow):
 a,sa,ca,ea=agg(Q,gA,allow);b,sb,cb,eb=agg(Q,gB,allow);err=np.mean(abs(a-b),-1);ok=allow&(ca>=2)&(cb>=2)&(ea<.050)&(eb<.050)&(err<.075);rgb=np.nan_to_num(.35*sa+.35*sb+.15*a+.15*b);return ok,err,rgb,ca,cb
# Coarse five-by-five grid per 1.5m square (six cells of candidate
# geometry per conventional terrace). Keep upper corridor exclusion.
pitch=1.5;lo=np.array([181.,534.]);hi=np.array([205.,558.]);xs=np.arange(lo[0],hi[0],pitch);zs=np.arange(lo[1],hi[1],pitch);GX,GZ=np.meshgrid(xs,zs);centers=np.c_[GX.ravel()+pitch/2,GZ.ravel()+pitch/2];off=np.linspace(-.6,.6,5);dx,dz=np.meshgrid(off,off);xz=centers[:,None,:]+np.c_[dx.ravel(),dz.ravel()][None,:,:];d=kd.query(xz.reshape(-1,2))[0].reshape(xz.shape[:-1]);allowed=(d>8.4)
# Avoid road and river extrapolation: only a bounded band around source-fit
# hull. The source-only colour match is not a survey of unmeasured plane.
near=cKDTree(hull).query(xz.reshape(-1,2))[0].reshape(xz.shape[:-1]);inh=tri.find_simplex(xz.reshape(-1,2)).reshape(xz.shape[:-1])>=0;allowed&=(near<10.)|inh
offs=np.array([-.45,-.30,-.15,0.,.15,.30,.45]);scores=[];cover=[];errs=[]
for offset in offs:
 Q=np.stack([xz[...,0],yy(xz)+offset,xz[...,1]],-1);ok,err,rgb,ca,cb=evaluate(Q,allowed);n=ok.sum(1);mae=np.nansum(np.where(ok,err,np.nan),axis=1)/np.maximum(n,1);frac=n/25.;score=np.where(n>=5,mae+.065*(1-frac),1.);scores.append(score);cover.append(frac);errs.append(mae);print('offset',offset,'qualified points',int(ok.sum()),flush=True)
S=np.array(scores);CV=np.array(cover);ER=np.array(errs);ib=np.argmin(S,axis=0);best=offs[ib];idx=np.arange(len(centers))
# Mark tile as eligible only if 0-offset plane is competitively supported
# (not fitted to a repeating pattern). Keep unsupported cells unknown.
planCover=CV[3];planErr=ER[3];bestScore=S[ib,idx];delta=S[3]-bestScore
# 40% in coarse samples, 2+ independent observations in each group;
# at least half tile corners away from old upper corridor, no texture
# extrapolation. Tile height still inferred outside measured hull.
corner_offsets=np.array([[-pitch/2,-pitch/2],[pitch/2,-pitch/2],[pitch/2,pitch/2],[-pitch/2,pitch/2]])
corner_safe=(kd.query((centers[:,None,:]+corner_offsets[None,:,:]).reshape(-1,2))[0].reshape(-1,4)>8.4).all(1)
keep=(planCover>=.28)&(planErr<.065)&(delta<.020)&(allowed.sum(1)>=20)&corner_safe
# retain only connected component touching measured hull or adjacent to it.
grid=keep.reshape(GX.shape);from scipy.ndimage import label
labels,nlab=label(grid,np.array([[0,1,0],[1,1,1],[0,1,0]]));inside=tri.find_simplex(centers)>=0;ids=set(labels.ravel()[inside & keep]);ids.discard(0);ifallback=np.isin(labels.ravel(),list(ids));keep=keep&ifallback
# A continuous per-tile chart: mark source pixels supported only; no
# blend across unseen space. Price of texture fill is explicitly reported.
texpitch=.05;w=int(round((hi[0]-lo[0])/texpitch));h=int(round((hi[1]-lo[1])/texpitch));xx=lo[0]+(np.arange(w)+.5)*texpitch;zz=lo[1]+(np.arange(h)+.5)*texpitch;X,Z=np.meshgrid(xx,zz);XZ=np.stack([X,Z],-1);I=np.clip(((X-lo[0])/pitch).astype(int),0,len(xs)-1);K=np.clip(((Z-lo[1])/pitch).astype(int),0,len(zs)-1);keep2=keep.reshape(GX.shape)[K,I];Q=np.stack([X,yy(XZ),Z],-1);allowed=keep2&(kd.query(XZ.reshape(-1,2))[0].reshape(h,w)>8.4)
# limit memory and process tiles in 80 row strips.
rgb=np.zeros((h,w,3),'f4');ok=np.zeros((h,w),bool);errs=np.zeros((h,w),'f4')
for j in range(0,h,80):
 k=min(h,j+80);o,e,c,_,_=evaluate(Q[j:k],allowed[j:k]);ok[j:k]=o;rgb[j:k]=c;errs[j:k]=np.nan_to_num(e,nan=1.)
rgba=np.concatenate([np.clip(rgb*255,0,255).astype('u1'),(ok*255).astype('u1')[...,None]],-1);Image.fromarray(rgba,'RGBA').save(O/'candidate-source-atlas-private.png')
res=[]
for i in reserve:
 c=sample(Q,i,allowed);good=ok&np.isfinite(c[...,0]);res.append({'index':i,'supportedTexels':int(good.sum()),'MAE':float(np.mean(abs(c-rgb)[good]))if good.any() else None})
# Actual geometry only in eligible tiles. All vertices stay on initial
# measured-plane extension, outside its true hull expressly inferred.
V=[];F=[];UV=[];tiles=[]
for idx in np.flatnonzero(keep):
 cy,cx=divmod(idx,len(xs));x0=xs[cx];z0=zs[cy];rr=np.array([[x0,z0],[x0+pitch,z0],[x0+pitch,z0+pitch],[x0,z0+pitch]])
 if kd.query(rr)[0].min()<=8.4:continue
 v=np.c_[rr[:,0],yy(rr),rr[:,1]];uv=np.c_[(rr[:,0]-lo[0])/(hi[0]-lo[0]),1-(rr[:,1]-lo[1])/(hi[1]-lo[1])];b0=len(V);V.extend(v);F.extend([[b0,b0+2,b0+1],[b0,b0+3,b0+2]]);UV.extend(uv);tiles.append({'cellXZ':[float(x0),float(z0)],'planCover':float(planCover[idx]),'photometricBestOffsetM':float(best[idx]),'planGroupMAE':float(planErr[idx]),'planScoreDelta':float(delta[idx])})
np.savez_compressed(O/'candidate-plane-mesh-private.npz',vertices=np.array(V,'f4'),triangles=np.array(F,'i4').reshape(-1,3),uv=np.array(UV,'f4').reshape(-1,2))
r={'trainGroups':[gA,gB],'disjointImageIndices':reserve,'coarseTilePitchM':pitch,'candidateCellsInScope':len(centers),'connectedEligibleCells':int(keep.sum()),'triangulatedCells':len(tiles),'inferredCandidateAreaM2':len(tiles)*pitch*pitch,'supportedTextureAreaM2':float(ok.sum()*texpitch**2),'sourceFitMeasuredHullAreaM2':grade['hullPlanAreaM2'],'sourcePlaneMedianGroupError':float(np.median(errs[ok]))if ok.any() else None,'reserveAppearanceDiagnostics':res,'offsetGridM':offs.tolist(),'tileScores':tiles,'limits':'Physical continuation hypothesis of the source-fit plane, outside measured hull not surveyed. Independent groups constrain scene appearance, repeating paving/occlusions and camera bias may create false support. Candidate contains only connected source-visible tiles, excludes old upper corridor; no navigation or actual visual improvement claim. Source texture only supported alpha; opaque fallback needed for unsupported texels. No raw/derivative image committed.'}
(O/'expanded-plane-evidence-public.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='tileScores'},flush=True)
