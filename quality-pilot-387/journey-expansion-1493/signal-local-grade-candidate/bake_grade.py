"""Bounded measured-grade patch only, full-pixel training appearance with two camera groups."""
import json,warnings,cv2,numpy as np
from scipy.spatial import ConvexHull,Delaunay
from crop_context import *
warnings.filterwarnings('ignore',message='All-NaN slice encountered');cv2.setNumThreads(1)
r=json.load(open(O/'grade-tracks-private.json'))['fits'];pts=np.array([q['xyz']for q in r.values()]);pit=np.array(json.load(open(P/'signal-lower-planter-candidate/tree-pit-fit-private.json'))['paramsXYZRadius'])[:3];pts=np.vstack([pts,pit]);center=pts.mean(0);A=np.c_[pts[:,0]-center[0],pts[:,2]-center[2],np.ones(len(pts))];coef=np.linalg.lstsq(A,pts[:,1],rcond=None)[0]
h=ConvexHull(pts[:,[0,2]]);hull=pts[h.vertices][:,[0,2]]
def yy(xz):return coef[0]*(xz[...,0]-center[0])+coef[1]*(xz[...,1]-center[2])+coef[2]
lo=hull.min(0);hi=hull.max(0);pitch=.035;w,hp=np.maximum(2,np.ceil((hi-lo)/pitch).astype(int));xx=lo[0]+(np.arange(w)+.5)/w*(hi[0]-lo[0]);zz=lo[1]+(np.arange(hp)+.5)/hp*(hi[1]-lo[1]);X,Z=np.meshgrid(xx,zz);xz=np.stack([X,Z],-1);q=np.stack([X,yy(xz),Z],-1);inside=Delaunay(hull).find_simplex(xz.reshape(-1,2)).reshape(hp,w)>=0
M=P/'west-full-masks-1564'
gA=[60,62,64,66,68,70,72];gB=[61,63,65,67,69,71,73];hold=[58,74]
def proj(q,c,r,h,w):
 v=(q-c)@r;dr=np.linalg.norm(v,axis=-1);mx=(np.mod(np.arctan2(v[...,0],-v[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');my=((.5-np.arcsin(v[...,1]/dr)/np.pi)*h-.5).astype('f4');return mx,my
def sample(q,i):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_COLOR);hh,ww=im.shape[:2];mx,my=proj(q,C[i],R[i],hh,ww);rgb=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255.
 lab=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);st=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0)>0;mask=cv2.erode((((lab==0)|(lab==1)|(lab==9))&st).astype('u1'),np.ones((3,3),'u1'))
 mh,mw=mask.shape;mx,my=proj(q,C[i],R[i],mh,mw);valid=(cv2.remap(mask,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0)&inside
 rgb[~valid]=np.nan;return rgb
def aggregate(ids):
 S=np.array([sample(q,i)for i in ids]);med=np.nanmedian(S,axis=0);err=np.mean(abs(S-med[None]),axis=-1);good=err<.085;cnt=good.sum(0);avg=np.nansum(np.where(good,err,np.nan),axis=0)/np.maximum(1,cnt);ix=np.where(good,err,999.).argmin(0);a,b=np.indices(cnt.shape);sharp=S[ix,a,b];return med,sharp,cnt,avg
a,sa,ca,ea=aggregate(gA);b,sb,cb,eb=aggregate(gB);err=np.mean(abs(a-b),-1);ok=inside&(ca>=2)&(cb>=2)&(ea<.050)&(eb<.050)&(err<.075)
rgb=np.nan_to_num(.35*sa+.35*sb+.15*a+.15*b);rgba=np.concatenate([np.clip(rgb*255,0,255).astype('u1'),np.where(ok,255,0).astype('u1')[...,None]],axis=-1);cv2.imwrite(str(O/'grade-local-dusk-private.png'),rgba[..., [2,1,0,3]])
valid=[]
for i in hold:
 c=sample(q,i);g=ok&np.isfinite(c[...,0])
 if g.sum()>10:valid.append({'index':i,'samples':int(g.sum()),'MAE':float(np.mean(abs(rgb-c)[g]))})
# Continuous hull geometry preserves sloped plane; UV atlas world aligned; no extension outside hull.
vv=np.c_[hull[:,0],yy(hull),hull[:,1]];uv=np.c_[(hull[:,0]-lo[0])/(hi[0]-lo[0]),1-(hull[:,1]-lo[1])/(hi[1]-lo[1])];V=[];F=[];UV=[];MM=[]
for k in range(1,len(hull)-1):
 ids=[0,k,k+1];a,b,c=vv[ids]
 if np.cross(b-a,c-a)[1]<0:ids=[0,k+1,k]
 j=len(V);V.extend(vv[ids]);F.append([j,j+1,j+2]);UV.append(uv[ids]);MM.append(0)
V=np.array(V,'f4');F=np.array(F,'i4');UV=np.array(UV,'f4');MM=np.array(MM,'i2');area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2
assert (area>1e-9).all()
np.savez_compressed(O/'local-grade-geometry-v1-private.npz',V=V,F=F,M=MM,UV=UV)
binbase=np.array(json.load(open(P/'signal-lower-landscape-1602/lower-fixture-measurements-public.json'))['features']['bin_base_left']['xyz']);pr={'format':'V=(X,Y,Z), Blender=(X,-Z,Y), triangle F, material M, per-corner UV; source atlas alpha means supported appearance not transparency','materials':[{'name':'bounded sloped lower plaza pavement source dusk','rgb':[.43,.40,.36],'roughness':.86,'observedAtlas':'grade-local-dusk-private.png','atlasAlphaMeaning':'source supported; alpha0 opaque fallback'}],'hullXZ':hull.tolist(),'hullPlanAreaM2':float(h.volume),'surfaceAreaM2':float(area.sum()),'gradePlaneCenterXYZ':center.tolist(),'gradePlaneXZSlopeIntercept':coef.tolist(),'pointResidualsM':(A@coef-pts[:,1]).tolist(),'gradePlaneYRange':np.array([yy(hull).min(),yy(hull).max()]).tolist(),'binBaseOutlierPredictedYM':float(yy(binbase[[0,2]])),'binBasePriorY':float(binbase[1]),'texturePitchM':pitch,'textureTexels':int(ok.sum()),'supportedTextureAreaM2':float(ok.sum()*np.prod((hi-lo)/[w,hp])),'twoGroupMedianRGBMAE':float(np.median(err[ok]))if ok.any()else None,'heightOnBenchReferenceXYZ':float(yy(np.array([191.223,544.928]))),'refinedTextureValidation':valid,'limits':'Plane fit only within convex hull of 10 manually triangulated pavement landmarks plus separately source-fit near tree pit. Outside is unknown. No continuity or route certification. All pixels are observed dusk appearance not optical albedo; plane is physical candidate not terrain survey. This patch must replace overlapping old flat geometry, not float above it; do not blend/extrapolate beyond evidence without separately validating grade.'}
(O/'local-grade-geometry-v1-public.json').write_text(json.dumps(pr,indent=2));print({k:v for k,v in pr.items()if k not in ['materials','hullXZ','format','limits']},flush=True)
