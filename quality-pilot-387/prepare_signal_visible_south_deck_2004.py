"""Training-only material appearance on the actual visible physical graded deck.
Use the measured renderer surface height rather than the hidden navigation
plane; independent photo comparison required before selection. No private pixels or source coordinates published."""
import numpy as np,json,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion,distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));dp=json.load(open(R/'south-visible-crowd-broad-plan-private.json'));P=np.array([q['position']for q in dp['positions']]);center=C[82,[0,2]]*[1,-1];d=np.linalg.norm(P[:,:2]-center,axis=1);G=P[d<14];assert len(G)>=8;A=np.c_[G[:,:2]-center,np.ones(len(G))];fit=np.linalg.lstsq(A,G[:,2],rcond=None)[0];res=A@fit-G[:,2];assert np.max(abs(res))<.035
F=(C[80,[0,2]]-C[84,[0,2]])*[1,-1];F/=np.linalg.norm(F);U=np.array([-F[1],F[0]]);length,width=16.,10.;N,H=800,500;xx=(np.arange(N)+.5)/N*length-2.;yy=(np.arange(H)+.5)/H*width-width/2;X,Y=np.meshgrid(xx,yy);W=np.zeros((H,N,3));W[...,:2]=center+X[...,None]*F+Y[...,None]*U;QH=np.load(R/'south-native-visible-deck-height-private.npz');Z=QH['height'];vis=QH['visible'];inds=distance_transform_edt(~vis,return_distances=False,return_indices=True);filled=Z[tuple(inds)];query=np.stack([Y,X],-1);W[...,2]=RegularGridInterpolator((QH['y'],QH['x']),filled)(query);surfaceSupport=RegularGridInterpolator((QH['y'],QH['x']),vis.astype(float))(query)>.99;W0=W[...,[0,2,1]]*[1,1,-1]
# Direct panorama sampling with original calibrated spherical projection.
# Limit to moderately close views and source angles with actual useful ground
# pixels. Consensus rejects many people, temporal transitions, occlusion.
train=tuple(dp['trainingRows']);images=[];depths=[]
for i in train:
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB')).astype(np.float32)/255;hh,ww=im.shape[:2];ray=W0-C[i];z=np.linalg.norm(ray,axis=-1);ray/=np.maximum(z[...,None],1e-8);l=ray@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);p=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap')for k in range(3)],-1);val=p.mean(-1);chrom=p.max(-1)-p.min(-1);valid=(ray[...,1]<-.16)&(z<32)&(z>2.5)&(chrom<.22)&(val>.16)&(val<.88);images.append(np.where(valid[...,None],p,np.nan));depths.append(z)
A=np.stack(images);count=np.isfinite(A[...,0]).sum(0)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);de=np.sqrt(np.nanmean((A-med)**2,-1));good=(count>=3)&(np.sum(np.isfinite(de)&(de<.065),axis=0)>=3);disagree=np.nanmedian(de,axis=0)
# Preserve near-sharp samples only where independently corroborated, avoiding
# median blur in joints: choose nearest agreeing source to the consensus.
D=np.stack(depths);score=np.where(np.isfinite(de)&(de<.065),D+30*de,np.inf);k=np.argmin(score,axis=0);a=np.take_along_axis(A,k[None,...,None],axis=0)[0];valid=np.isfinite(a).all(-1);good&=valid&surfaceSupport;good=binary_erosion(good,iterations=2)
# Soft mask protects unobserved holes and varying path edge. Texture is source
# encoded, not claimed calibrated surface albedo; evaluate actual materials.
mask=np.clip(gaussian_filter(good.astype(float),1.2),0,1)*good;col=np.nanmedian(med[good],axis=0);assert good.sum()>1500 and np.isfinite(col).all();tex=np.broadcast_to(col,(H,N,3)).copy();tex[good]=a[good];Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'south-visible-deck-atlas-private.png');Image.fromarray(np.uint8(mask*255)).save(R/'south-visible-deck-mask-private.png');out=dict(trainingRows=list(train),planeSamples=len(G),planeMedianResidualM=float(np.median(abs(res))),planeMaxResidualM=float(np.max(abs(res))),center=center.tolist(),forward=F.tolist(),side=U.tolist(),plane=fit.tolist(),length=length,width=width,startAlong=-2.,resolution=[N,H],actualRenderedDeckProbes=int(vis.sum()),supportOnVisibleDeck=True,supportedTexels=int(good.sum()),supportedAreaM2=float(good.mean()*width*length),fallbackColor=col.tolist(),limits='Source-encoded actual visible deck appearance candidate, not calibrated light-independent albedo. Independent physical ray validation and actual photo comparisons required.');(R/'south-visible-deck-atlas-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('center','forward','side','plane')},flush=True)
