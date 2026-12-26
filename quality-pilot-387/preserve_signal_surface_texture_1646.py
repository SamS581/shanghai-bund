"""Re-use previous qualified source atlas support where the new continuous
paving candidate agrees in height and has no observed pixel. No new
independent evidence, never overwrite current observed pixels. Owner-only
source derivative; public report aggregate only."""
import numpy as np,json
from pathlib import Path
from PIL import Image
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';D=J/'signal-plaza-paving-bands-candidate';old=J/'signal-expanded-plane-1627';O=J/'signal-paving-preserved-atlas-1646';O.mkdir(exist_ok=True);q=json.load(open(D/'continuous-plaza-geometry-v1-public.json'));g=json.load(open(old/'expanded-plane-evidence-public.json'));A=np.load(D/'continuous-plaza-geometry-v1-private.npz');B=np.load(old/'candidate-plane-mesh-private.npz');new=np.array(Image.open(D/'plaza-observed-dusk-private.png').convert('RGBA'));prior=np.array(Image.open(old/'candidate-source-atlas-private.png').convert('RGBA'));h,w=new.shape[:2];ph,pw=prior.shape[:2];lo,hi=np.array(q['observedAtlasBoundsST']);origin=np.array(q['originXZ']);dS=np.array(q['directionS_XZ']);dT=np.array(q['directionT_XZ']);S,T=np.meshgrid(lo[0]+(np.arange(w)+.5)/w*(hi[0]-lo[0]),lo[1]+(np.arange(h)+.5)/h*(hi[1]-lo[1]));X=origin[0]+S*dS[0]+T*dT[0];Z=origin[1]+S*dS[1]+T*dT[1];
# Exact original affine old texture UV and fitted plane from its vertices.
VB=B['vertices'];B0=np.c_[VB[:,0],VB[:,2],np.ones(len(VB))];uvmap=np.linalg.lstsq(B0,B['uv'],rcond=None)[0];grade=np.linalg.lstsq(B0,VB[:,1],rcond=None)[0];worlds=np.stack([X,Z,np.ones_like(X)],2);uv=worlds@uvmap;Yold=worlds@grade;validUV=(uv[:,:,0]>=0)&(uv[:,:,0]<1)&(uv[:,:,1]>0)&(uv[:,:,1]<=1);x=np.clip(np.floor(uv[:,:,0]*pw).astype(int),0,pw-1);y=np.clip(np.floor((1-uv[:,:,1])*ph).astype(int),0,ph-1);oldRGBA=prior[y,x];tile=np.zeros((h,w),bool);pitch=g['coarseTilePitchM']
for a in g['tileScores']:
 x0,z0=a['cellXZ'];tile|=(X>=x0)&(X<x0+pitch)&(Z>=z0)&(Z<z0+pitch)
# Rasterize precise new candidate triangle height (pixel centers), not an
# extrapolated physical floor beyond this mesh.
V=A['V'];F=A['F'];U=A['UV'];M=A['M'];yn=np.full((h,w),np.nan);mat=np.full((h,w),-1,int)
for fi,(face,uv3)in enumerate(zip(F,U)):
 xy=np.c_[uv3[:,0]*w,(1-uv3[:,1])*h];xl=max(0,int(np.floor(xy[:,0].min())));xh=min(w,int(np.ceil(xy[:,0].max()))+1);yl=max(0,int(np.floor(xy[:,1].min())));yh=min(h,int(np.ceil(xy[:,1].max()))+1)
 if xh<=xl or yh<=yl:continue
 d1=xy[1]-xy[0];d2=xy[2]-xy[0];det=d1[0]*d2[1]-d1[1]*d2[0]
 if abs(det)<1e-8:continue
 xx,yy=np.meshgrid(np.arange(xl,xh)+.5-xy[0,0],np.arange(yl,yh)+.5-xy[0,1]);u=(xx*d2[1]-yy*d2[0])/det;v=(d1[0]*yy-d1[1]*xx)/det;ok=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6);y0,y1,y2=V[face,1];view=yn[yl:yh,xl:xh];view[ok]=y0+u[ok]*(y1-y0)+v[ok]*(y2-y0);mv=mat[yl:yh,xl:xh];mv[ok]=M[fi]
base=np.isfinite(yn)&validUV&tile&(oldRGBA[:,:,3]==255);delta=np.abs(yn-Yold);within=base&(delta<=.055);prev=new[:,:,3]==255;reuse=within&~prev;overlap=within&prev;diff=np.abs(oldRGBA[:,:,:3].astype(float)-new[:,:,:3].astype(float))/255.;accepted=new.copy();accepted[reuse]=oldRGBA[reuse];prov=np.zeros((h,w),np.uint8);prov[prev]=170;prov[reuse]=255;assert np.array_equal(accepted[prev],new[prev]);Image.fromarray(accepted).save(O/'plaza-observed-reused-old-private.png');Image.fromarray(prov).save(O/'source-provenance-private.png');area=(hi[0]-lo[0])*(hi[1]-lo[1])/(w*h)
rep={'previousNewObservedTexelsUnchanged':int(prev.sum()),'additionalPriorQualifiedTexelsReused':int(reuse.sum()),'additionalPriorQualifiedAreaM2':float(reuse.sum()*area),'oldAndNewOverlapTexels':int(overlap.sum()),'oldAndNewOverlapMeanRGBAbs':float(diff[overlap].mean())if overlap.any()else None,'reuseByPhysicalMaterial':{str(i):float((reuse&(mat==i)).sum()*area)for i in (0,1,2)},'maximumPermittedPlaneDisagreementM':.055,'actualOldUVFitResidual':float(np.max(abs(B0@uvmap-B['uv']))),'reusedHeightMedianDisagreementM':float(np.nanmedian(delta[reuse]))if reuse.any()else None,'limits':'Existing previously qualified source support only, nearest resampling onto reconstructed new candidate floor. Source groups overlap across earlier fits; not new independent support or surveyed geometry. Old/new observed contradictions not overwritten. Physical fallback only where both unavailable.'};(O/'preserved-source-texture-public.json').write_text(json.dumps(rep,indent=2));print(rep)
