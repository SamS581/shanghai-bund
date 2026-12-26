"""First real dense geometry pilot for the qualified DAY 1351 metric
candidate network. Use only original training photos and fixed prior
camera parameters; rectified SGBM, bidirectional disparities, static masks,
and 3D voxel agreement across independent image pairs. No heldout colors."""
from pathlib import Path
import json,itertools,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'dense-1353';o.mkdir(exist_ok=True);J=json.load(open(p/'prior-bundle-poses-1351-private.json'));assert J['qualifiedMetricCandidate'];Q=J['poses'];cv2.setNumThreads(2)
W,H=1260,945;D={};data=json.load(open(p/'input-1349-private.json'));assert all(q['role']=='training-only' for q in data)
for k,x in Q.items():
 im=cv2.imread(str(p/'images'/k));assert im is not None;im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);ma=cv2.imread(str(p/'masks'/(k+'.png')),0);ma=cv2.resize(ma,(W,H),interpolation=cv2.INTER_NEAREST)
 fx,fy,cx,cy=np.asarray(x['Knormalized'])*[W,H,W,H];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]],'f8');dist=np.array([*x['radial'],0.,0.,0.]);D[k]={'C':np.asarray(x['C']),'R':np.asarray(x['R']),'K':K,'dist':dist,'im':im,'mask':ma}
pairs=[]
for a,b in itertools.combinations(Q,2):
 A,B=D[a],D[b];d=B['C']-A['C'];dist=np.linalg.norm(d);u=A['R'][2];v=B['R'][2];angle=np.degrees(np.arccos(np.clip(u@v,-1,1)));lat=np.linalg.norm(d-(d@u)*u)/dist
 if 2<dist<13 and angle<22 and lat>.65:pairs.append((a,b,float(dist),float(angle),float(lat)))
# All 12 eligible geometric pairs; no heldout image. Geometry test may
# reject a rectification that has vertical disparity/poor overlap.
cloud=[];rows=[];C=Image.new('RGB',(1200,300*((len(pairs)+3)//4)),'#222');dr=ImageDraw.Draw(C)
for j,(a,b,base,ang,lat) in enumerate(pairs):
 A,B=D[a],D[b];R=B['R']@A['R'].T;T=B['R']@(A['C']-B['C']);R1,R2,P1,P2,QQ,roi1,roi2=cv2.stereoRectify(A['K'],A['dist'],B['K'],B['dist'],(W,H),R,T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
 if abs(P2[0,3])<abs(P2[1,3]) or not 100<P1[0,0]<2500:
  rows.append({'a':a,'b':b,'baselineM':base,'status':'rejected rectification geometry','focalPx':float(P1[0,0])});continue
 mm1=cv2.initUndistortRectifyMap(A['K'],A['dist'],R1,P1,(W,H),cv2.CV_32FC1);mm2=cv2.initUndistortRectifyMap(B['K'],B['dist'],R2,P2,(W,H),cv2.CV_32FC1);L=cv2.remap(A['im'],*mm1,cv2.INTER_LINEAR);RR=cv2.remap(B['im'],*mm2,cv2.INTER_LINEAR);m1=cv2.remap(A['mask'],*mm1,cv2.INTER_NEAREST)>0;m2=cv2.remap(B['mask'],*mm2,cv2.INTER_NEAREST)>0
 # SGBM both directions, accept only pixels whose backmatch lands at the
 # same source pixel. Positive or negative disparity determined by baseline.
 ndisp=384;mi=0 if P2[0,3]<0 else -ndisp;mi2=-mi-ndisp
 def disparity(x,y,m):
  s=cv2.StereoSGBM_create(minDisparity=m,numDisparities=ndisp,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=11,speckleWindowSize=70,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
  return s.compute(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),cv2.cvtColor(y,cv2.COLOR_BGR2GRAY)).astype('f4')/16
 dl=disparity(L,RR,mi);d2=disparity(RR,L,mi2);Y,X=np.mgrid[:H,:W];xr=(X-dl).astype('f4');yb=Y.astype('f4');rev=cv2.remap(d2,xr,yb,cv2.INTER_NEAREST,borderValue=1e5);mr=cv2.remap(m2.astype('u1'),xr,yb,cv2.INTER_NEAREST)>0
 good=(dl>mi+.1)&(rev>mi2+.1)&(abs(dl+rev)<1.)&(xr>2)&(xr<W-3)&m1&mr&(abs(dl)>1.2)
 pts=cv2.reprojectImageTo3D(dl,QQ);P=pts@R1@A['R']+A['C'];rg=np.linalg.norm(P-A['C'],axis=-1);good&=np.isfinite(P).all(-1)&(rg>3)&(rg<200)&(pts[...,2]>0)
 # Use every other point to bound runtime, preserve original color and
 # exact source/pair provenance for independent voxel corroboration.
 sub=good&(Y%2==0)&(X%2==0);v=P[sub];rgb=L[sub][:,::-1];near=rg[sub]<35;cloud.append((v,rgb,np.full(len(v),j,'i4')))
 rows.append({'a':a,'b':b,'baselineM':base,'viewAngleDeg':ang,'rectifiedFocalPx':float(P1[0,0]),'bidirectionalStaticPixels':int(good.sum()),'samplePoints':len(v),'within35M':int(near.sum()),'status':'candidate'});print(rows[-1],flush=True)
 depth=np.zeros((H,W),'u1');depth[good]=np.uint8(np.clip(255*(1-np.log(np.maximum(rg[good],3)/3)/np.log(200/3)),0,255));proof=cv2.applyColorMap(depth,cv2.COLORMAP_TURBO);proof[~good]=0;I=Image.fromarray(proof[:,:,::-1]);I.thumbnail((300,260));x=j%4*300;y=j//4*300;C.paste(I,(x,y));dr.text((x+3,y+263),a.split('/')[-1]+' '+b.split('/')[-1],fill='white');dr.text((x+3,y+280),f'{len(v)} static LR points',fill='white')
assert cloud
P=np.concatenate([a[0] for a in cloud]);rgb=np.concatenate([a[1] for a in cloud]);pair=np.concatenate([a[2] for a in cloud]);# conservative 0.4m world voxel, at least two disjoint source pairs
grid=np.floor(P/.4).astype('i4');uniq,inv=np.unique(grid,axis=0,return_inverse=True);order=np.argsort(inv);ss=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1,len(order)];V=[];colors=[];supports=[]
for a,b in zip(ss[:-1],ss[1:]):
 ii=order[a:b];j=np.unique(pair[ii]);ok=any(not ({pairs[x][0],pairs[x][1]}&{pairs[y][0],pairs[y][1]}) for x,y in itertools.combinations(j,2))
 if not ok:continue
 V.append(np.median(P[ii],axis=0));colors.append(np.median(rgb[ii],axis=0));supports.append(len(j))
V=np.asarray(V).reshape(-1,3);colors=np.asarray(colors).reshape(-1,3);np.savez_compressed(o/'multi-pair-voxels-1353-private.npz',positions=V,colors=colors,support=supports)
np.savez_compressed(o/'pair-points-1353-private.npz',positions=P.astype('f4'),colors=rgb,pair=pair)
C.save(o/'pair-depth-1353-private.jpg',quality=91);rep={'pairRows':rows,'totalStaticBidirectionalSamples':len(P),'disjointPairAgreedVoxels':len(V),'voxelM':.4,'limits':'Fixed 1351 candidate metric poses, source static strips, SGBM LR consistency; >=2 disjoint pairs in common 0.4m world voxel is a conservative corroboration proxy, not exact surfaces. No holdout colors and no actual final render.'};(o/'dense-1353-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
