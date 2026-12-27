"""Actual 3-training-photo ground radiance on a bounded small side platform.
The near/far photographed edge geometry defines the plan and constrained
plane; inferred outside supported image texels remains separately masked.
No final whole-photo reserve images read."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'));D=np.load(O/'stairwell-platform-edge-plane-private.npz');c=D['origin'];a=D['along'];n=D['normal'];fit=np.load(O/'stairwell-platform-constrained-sweep-private.npz')['candidate'];near=np.load(O/'stairwall-guard-post-triangulated-private.npz');far=np.load(O/'stairwell-far-guard-fit-private.npz')
# Right far rail turn actual curb foot/top triangulated from three camera
# annotations. It anchors the boundary; the left uncertain segment inferred.
obs={67:[[655,217],[632,241]],68:[[679,240],[656,261]],69:[[565,243],[560,260]]}
corners=[];errs=[]
for k in range(2):
 M=[];rhs=[]
 for row in obs:
  q=f[str(row)];x,y=obs[row][k];ray=np.array([x*2-q['W']/2,y*2-q['H']/2,q['F']])@np.array(q['frame']);ray/=np.linalg.norm(ray);m=np.eye(3)-np.outer(ray,ray);M.append(m);rhs.append(m@np.array(q['C']))
 P=np.linalg.solve(sum(M),sum(rhs));corners.append(P);err=[]
 for row in obs:
  q=f[str(row)];v=(P-np.array(q['C']))@np.array(q['frame']).T;px=(v[:2]/v[2]*q['F']+[q['W']/2,q['H']/2])*.5;err.append(float(np.linalg.norm(px-obs[row][k])))
 errs.append(err)
cornerTop,cornerFoot=corners
# Use three physically consistent far posts and the measured turn; the
# fourth qualified post's 30cm height residual was rejected for platform.
farF=np.r_[far['foot'][1:4],cornerFoot[None]];farT=np.r_[far['top'][1:4],cornerTop[None]]
fu=(farF-c)@a;fv=(farF-c)@n;farLine=np.polyfit(fu,fv,1)
nu=(near['foot']-c)@a;nv=(near['foot']-c)@n;nearLine=np.polyfit(nu[:5],nv[:5],1)
u0=float(nu.min());u1=float((cornerFoot-c)@a);print('edge bounds',u0,u1,'near',nearLine,'far',farLine,'corner errors',errs,flush=True)
# Slightly inset stone floor behind the near crest, inside the raised far curb.
v0=.12;v1=float(np.polyval(farLine,[u0,u1]).max()+.2)
W=int(np.ceil((u1-u0)*190));H=int(np.ceil((v1-v0)*190));xx,yy=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
U=u0+(u1-u0)*xx;V=v0+(v1-v0)*yy;floor=(V>np.polyval(nearLine,U)+.10)&(V<np.polyval(farLine,U)-.10)
P=c[None,None]+U[...,None]*a+V[...,None]*n;P[:,:,1]=fit[0]+fit[1]*U+fit[2]*V
# The native photo source masks cover the actually visible platform ground
# including some gaps between rail rods; color agreement excludes occluders.
# Coarse ground strip masks from previous fit, restricted further using
# intensity gate and multi-view agreement. No people/rail texture asserted.
polys={67:[[353,227],[393,228],[625,250],[638,255],[630,269],[365,239]],68:[[375,224],[425,228],[650,282],[659,294],[378,237]],69:[[349,224],[375,219],[573,280],[583,293],[345,235]]}
stats=[];cols=[];masks=[]
for row in [67,68,69]:
 q=f[str(row)];A=np.array(q['frame']);C=np.array(q['C']);co=(P-C)@A.T;xy=co[:,:,:2]/co[:,:,2,None]*q['F']+[q['W']/2-.5,q['H']/2-.5]
 im=cv2.imread(str(O/f'wall-view{row}-private.jpg'));mask=np.zeros(im.shape[:2],np.uint8);cv2.fillConvexPoly(mask,np.array(polys[row],np.int32)*2,255);mask=cv2.erode(mask,np.ones((5,5),np.uint8))
 x=xy[:,:,0].astype('float32');y=xy[:,:,1].astype('float32');col=cv2.remap(im,x,y,cv2.INTER_LINEAR);mask=cv2.remap(mask,x,y,cv2.INTER_NEAREST)>0
 hsv=cv2.cvtColor(col,cv2.COLOR_BGR2HSV);isYellow=(hsv[:,:,0]>13)&(hsv[:,:,0]<40)&(hsv[:,:,1]>48)&(hsv[:,:,2]>135)
 gate=mask&floor&(co[:,:,2]>0)&(hsv[:,:,2]>64)&(hsv[:,:,2]<238)&((hsv[:,:,1]<88)|isYellow)
 # The first multi-view atlas exposed near railing strands crossing the
 # ground; their similar source projections are NOT genuine ground texture.
 # Conservatively discard every ground ray that crosses the measured near
 # rail's entire height envelope, including visually open gaps. New
 # physical rods will render separately and cannot be baked twice.
 cu=float((C-c)@a);cv=float((C-c)@n);cd=cv-float(np.polyval(nearLine,cu));pd=V-np.polyval(nearLine,U)
 t=-cd/np.where(abs(pd-cd)>1e-9,pd-cd,1.e-9);crossU=cu+t*(U-cu);crossY=C[1]+t*(P[:,:,1]-C[1])
 topfit=np.polyfit(nu,near['top'][:,1],1);basefit=np.polyfit(nu[:5],near['foot'][:5,1],1)
 occluded=(t>0)&(t<1)&(crossY>=np.polyval(basefit,crossU)-.12)&(crossY<=np.polyval(topfit,crossU)+.26)
 gate&=~occluded

 cols.append(col.astype(np.float32));masks.append(gate);stats.append({'row':row,'visibilityColourGateSamples':int(gate.sum())})
cols=np.stack(cols);valid=np.stack(masks);med=np.nanmedian(np.where(valid[...,None],cols,np.nan),axis=0);med=np.where(np.isfinite(med),med,120);dev=abs(cols-med[None]).mean(3);good=valid&(dev<21)
count=good.sum(0);observed=count>=2;choice=np.argmax(good,axis=0);Y,X=np.mgrid[:H,:W];out=cols[choice,Y,X];out[~observed]=med[~observed]
# Only a bounded small inpaint within 9cm from directly corroborated stone.
dist,nearIdx=distance_transform_edt(~observed,return_indices=True);fill=(~observed)&(dist<18)&floor;out[fill]=out[nearIdx[0][fill],nearIdx[1][fill]]
# Photo alpha fades at observed boundaries; physical slab fallback beyond
# remains separate. A tiny single-photo color speck is not selected.
alpha=(observed|fill).astype(np.float32);alpha*=np.where(observed,1,np.clip(1-dist/18,0,1)*.82);alpha*=floor
edge=np.minimum.reduce([U-u0,u1-U,V-np.polyval(nearLine,U)-.10,np.polyval(farLine,U)-V-.10]);alpha*=np.clip(edge/.15,0,1)
rgba=np.dstack([np.uint8(np.clip(out,0,255)),np.uint8(np.clip(alpha,0,1)*255)])
cv2.imwrite(str(O/'stairwell-local-platform-atlas-private.png'),rgba[::-1])
np.savez_compressed(O/'stairwell-local-platform-private.npz',origin=c,along=a,normal=n,fit=fit,nearLine=nearLine,farLine=farLine,nearFoot=near['foot'],nearTop=near['top'],farFoot=farF,farTop=farT,uBounds=[u0,u1],vBounds=[v0,v1])
rep={'worldLength':float(u1-u0),'worldWidthRange':[float(np.polyval(farLine,u0)-np.polyval(nearLine,u0)),float(np.polyval(farLine,u1)-np.polyval(nearLine,u1))],'atlas':[W,H],'observedTexels':int(observed.sum()),'observedAreaM2':float(observed.sum()/190**2),'boundedFillTexels':int(fill.sum()),'sourceStats':stats,'rightCornerTopErrorPx':errs[0],'rightCornerFootErrorPx':errs[1],'limits':'Three actual training camera photos using source ground masks, >=2 source consistency plus conservative measured rail height-envelope occlusion rejection. Candidate plane constrained by measured supports and third training texture comparison. Outside accepted ground texture explicitly inferred; final reserves not accessed.'}
(O/'stairwell-local-platform-atlas-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
