"""Fill missing fixed-mesh night texels from newly calibrated licensed public sources.
Only actual photo colour where visible world geometry and a conservative lit-city
image mask agree. Pose fits are provisional, not a new independent survey."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageOps
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
out=Path('quality-pilot-387/skyline-anchor');night=Path('quality-pilot-387/assets/night');refs=json.load(open(night/'calibration-report.json'))['sources'];a=json.load(open(out/'anchor-candidates.json'))[0];C=np.asarray(a['cameraWorldM']);R=np.asarray(a['rotationWorldToCamera']);K=np.asarray(a['intrinsicsNormalized']);mesh=np.load(out/'skyline-refined-mesh.npz');pc=(mesh['positions']-C)@R.T;u=np.rint((pc[:,0]/pc[:,2]*K[0]+K[2])*512-.5).astype(int);v=np.rint((pc[:,1]/pc[:,2]*K[1]+K[3])*512-.5).astype(int);D=np.full((512,512),np.inf,'f4');good=(pc[:,2]>180)&(u>=0)&(u<512)&(v>=0)&(v<512);np.minimum.at(D,(v[good],u[good]),pc[good,2]);valid=np.isfinite(D);dist,idx=distance_transform_edt(~valid,return_indices=True);D=D[tuple(idx)]
N=1536;dusk=np.asarray(Image.open(out/'skyline-refined-color.png').resize((N,N),Image.Resampling.LANCZOS));old=np.asarray(Image.open(out/'skyline-night-private.png')).copy();A=dusk[...,3];rgb=dusk[...,:3].astype('f4')/255.;ys,xs=np.where(A>127);base=rgb[ys,xs];ys0,xs0=np.mgrid[:N,:N].astype('f4');dep=cv2.resize(D,(N,N),interpolation=cv2.INTER_NEAREST);ray=np.stack([((xs0+.5)/N-K[2])/K[0],((ys0+.5)/N-K[3])/K[1],np.ones_like(xs0)],-1)@R;P=(C+ray*dep[...,None])[ys,xs]
lum=base.mean(1,keepdims=True);bright=np.clip((lum-.42)*1.7,0,1);warm=np.clip((base[:,0:1]-base[:,2:3])*2,0,1);fallback=np.uint8(np.clip((base*.17+base*bright*(.35+.22*warm))*255+.5,0,255));existing=old[ys,xs,:3];missing=np.max(abs(existing.astype('i2')-fallback.astype('i2')),axis=1)<=1
best=np.full(len(P),-1.,'f4');result=existing.copy();report=[]
for rank,s in enumerate(refs):
 if s['medianFitPx']>5 or s['medianLeaveOneOutPx']>12:continue
 im=np.asarray(ImageOps.exif_transpose(Image.open(night/s['source'])).convert('RGB'));H,W=im.shape[:2];smallH=round(H/W*1200);small=cv2.resize(im,(1200,smallH),interpolation=cv2.INTER_AREA)
 # Restrict to source city elevation (water not projected) and actual illuminated
 # facade neighborhoods rather than night sky. Dark building holes remain unproven.
 baseline=600 if rank==0 else 630;gray=small.mean(-1);city=gray>22;city[baseline:]=False
 city=cv2.morphologyEx(city.astype('u1'),cv2.MORPH_CLOSE,np.ones((7,7),'u1'));city=cv2.dilate(city,np.ones((5,5),'u1'))
 Q=np.asarray(s['rotationWorldToCamera']);AC=np.asarray(s['cameraWorldM']);f=s['focalPxAt1200'];pc=(P-AC)@Q.T;z=pc[:,2];u=pc[:,0]/np.maximum(z,.01)*f+600;v=pc[:,1]/np.maximum(z,.01)*f+smallH/2
 ix=np.rint(u).astype('i4');iy=np.rint(v).astype('i4');g=(z>100)&(ix>=1)&(ix<1199)&(iy>=1)&(iy<min(smallH-1,baseline));j=np.where(g)[0]
 # Prior fixed surface self-occlusion test in the public source camera.
 Z=np.full((smallH,1200),np.inf,'f4');np.minimum.at(Z,(iy[j],ix[j]),z[j]);Z=cv2.erode(Z,np.ones((3,3),'u1'))
 j=j[(city[iy[j],ix[j]]>0)&(abs(z[j]-Z[iy[j],ix[j]])<np.maximum(22,z[j]*.04))&missing[j]]
 # Sample true original resolution; choose first credible photo or alternate
 # with stronger projected visibility. Do not blend differing illumination events.
 count=0
 for k in range(0,len(j),20000):
  jj=j[k:k+20000];xx=(u[jj]*W/1200).astype('f4').reshape(-1,1);yy=(v[jj]*H/smallH).astype('f4').reshape(-1,1);c=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[:,0]
  sc=(1-np.clip(abs(z[jj]-Z[iy[jj],ix[jj]])/(.04*z[jj]+1e-5),0,.8))*(1 if rank==0 else .79);choose=sc>best[jj];ii=jj[choose];result[ii]=c[choose];best[ii]=sc[choose];count+=len(ii)
 report.append({'source':s['source'],'credits':'see public source manifest','pixelsAcceptedThisPass':count,'calibrationMedianPx1200':s['medianFitPx'],'leaveOneLandmarkOutMedianPx1200':s['medianLeaveOneOutPx']})
old[ys,xs,:3]=result;Image.fromarray(old).save(out/'skyline-night-public-expanded-private.png',compress_level=5)
r={'eligiblePixels':int(len(P)),'earlierObservedPixels':int((~missing).sum()),'publicExtensionPixels':int((best>=0).sum()),'combinedCoverage':float(((~missing)|(best>=0)).mean()),'results':report,'limits':'New public poses approximate; geometric self-occlusion and actual source lit-city mask; no quantitative heldout image validation. Combined texture includes previous private photo derivatives; keep file private.'};(out/'night-expanded-aggregate.json').write_text(json.dumps(r,indent=2));print(r)
