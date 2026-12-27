"""Reconstruct globally fixed upper landmark skins using both training anchors.
Fit one common physical plane for each landmark from cross-view measured depth
instead of independently projecting different facade copies. This deliberately
does not reconstruct unseen lower/side surfaces; source outlines have explicit
SWFC aperture polygons. Training-view shape agreement reported before reserve test.
"""
import numpy as np,cv2,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,W,H,F,cx,cy,load
specs={53:{'Shanghai-Tower':(877,174,929,390),'Oriental-Pearl':(309,215,350,470),'SWFC':(814,300,859,388),'green-high':(584,363,653,432),'bright-green':(668,385,718,530),'gold-building':(740,367,801,530)},77:{'Shanghai-Tower':(824,175,872,390),'Oriental-Pearl':(238,220,282,465),'SWFC':(777,304,814,388),'green-high':(523,368,577,430),'bright-green':(587,391,635,529),'gold-building':(651,370,712,529)}}
apertures={53:np.array([[831,324],[847,317],[843,332],[834,335]],np.int32),77:np.array([[785,327],[803,321],[799,335],[786,338]],np.int32)}
origin=C[53];world_basis=A
def mask(i,name):
 x0,y0,x1,y1=specs[i][name];r=np.load(O/f'dense-ref{i}-private.npz')['skyline'];out=np.zeros((H,W),np.uint8);out[y0:y1,x0:x1]=r[y0:y1,x0:x1]
 if name=='SWFC':cv2.fillConvexPoly(out,apertures[i],0)
 # Conservative exposed region. Ignore sky-connected noise; preserve even small thin antenna in ROI.
 return out.astype(bool)
reports=[];allpos=[];alluv=[];allfaces=[];face_names=[];cell_offset=0;gate_depth=np.zeros((H,W),np.float32);sky_mask=np.zeros((H,W),bool);coverage=np.zeros((H,W),np.float32)
for name in specs[53]:
 supports=[];weights=[]
 for i in [53,77]:
  d=np.load(O/f'east-native-surface{i}-private.npz');p=d['position'];uv=d['uv'];x=np.rint(uv[:,0]*W-.5).astype(int);y=np.rint((1-uv[:,1])*H-.5).astype(int);m=mask(i,name)[y,x]&d['observed']
  supports.extend(p[m]);weights.extend(np.where(d['supported'][m],1.4,1.))
 P=np.array(supports);V=(P-origin)@A.T;X,Y,Z=V.T;xc=np.median(X);yc=np.median(Y);scale=np.median(Z);B=np.c_[(X-xc)/100,(Y-yc)/150,np.ones(len(X))]
 # Physically common plane in shared east frame: z=a*x+b*y+c. Curved landmark
 # upper shells are local visible skin approximations; no claims of complete volume.
 fit=least_squares(lambda p:np.r_[(B@p-Z)*np.sqrt(weights),.12*p[0],.3*p[1]], [0,0,scale],bounds=([-190,-90,scale*.8],[190,90,scale*1.2]),loss='soft_l1',f_scale=25,max_nfev=30)
 a,b,c=fit.x;err=np.abs(B@fit.x-Z)
 # Primary clean photograph 53. Intersect its fixed silhouette rays with shared world plane.
 m=mask(53,name);v,u=np.nonzero(m);rx=(u+.5-cx)/F;ry=(v+.5-cy)/F
 depth=(c-a*xc/100-b*yc/150)/(1-a*rx/100-b*ry/150)
 valid=(depth>320)&(depth<2100);u,v,depth=u[valid],v[valid],depth[valid];
 # Continuous image-grid triangles, no depth steps inside the building.
 pts=np.c_[(u+.5-cx)*depth/F,(v+.5-cy)*depth/F,depth]@A+origin
 tex=np.c_[(u+.5)/W,1-(v+.5)/H];vid=np.full((H,W),-1,np.int32);vid[v,u]=np.arange(len(u),dtype=np.int32)
 h=vid[:-1,:-1];j=vid[:-1,1:];k=vid[1:,:-1];l=vid[1:,1:]
 tri=np.concatenate([np.stack([h,k,j],2).reshape(-1,3),np.stack([j,k,l],2).reshape(-1,3)]);tri=tri[np.all(tri>=0,axis=1)]
 
 # Training-only reprojected outline check (pixel splat), target conservative ROI.
 tgt=mask(77,name);v2=(pts-C[77])@A.T;xy=v2[:,:2]/v2[:,2,None]*F+[cx-.5,cy-.5];xx,yy=np.rint(xy).astype(int).T;valid=(xx>=0)&(xx<W)&(yy>=0)&(yy<H)
 rep=np.zeros((H,W),np.uint8);rep[yy[valid],xx[valid]]=1;rep=cv2.morphologyEx(rep,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(bool)
 box=specs[77][name];compare=np.zeros((H,W),bool);compare[box[1]:box[3],box[0]:box[2]]=True
 inter=(rep&tgt&compare).sum();union=((rep|tgt)&compare).sum()
 qual=inter/max(union,1)>=.70
 reports.append({'selectedForTrial':bool(qual),'landmark':name,'combinedStereoAnchorCount':len(P),'medianAnchorResidualM':float(np.median(err)),'medianRelativeResidual':float(np.median(err/Z)),'training77MaskIoU':float(inter/max(union,1)),'vertices':len(pts),'triangles':len(tri)})
 # confidently clear known-sky footprint around upper exposed silhouette, no lower extrapolation
 if not qual:continue
 allpos.append(pts);alluv.append(tex);allfaces.append(tri+cell_offset);cell_offset+=len(pts);face_names.append(name)
 x0,y0,x1,y1=specs[53][name];roi=np.zeros((H,W),bool);roi[y0:y1,x0:x1]=True
 # Fade only near the artificial lower cutoff; side/top silhouettes use the source mask.
 coverage[v,u]=np.maximum(coverage[v,u],np.clip((y1-v)/15,0,1))
 gate_depth[v,u]=depth
 # A conservative near-silhouette band where training photo shows definitely empty sky,
 # plus the explicitly outlined SWFC aperture. Attach the plane's expected depth here
 # so unrelated geometry at a different range cannot be erased.
 dist=cv2.dilate(m.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
 sm=roi&dist&~m
 if name=='SWFC':
  hmask=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(hmask,apertures[53],1);sm|=hmask.astype(bool)
 sy,sx=np.nonzero(sm);rrx=(sx+.5-cx)/F;rry=(sy+.5-cy)/F
 sd=(c-a*xc/100-b*yc/150)/(1-a*rrx/100-b*rry/150)
 gate_depth[sy,sx]=sd;sky_mask[sy,sx]=True
np.savez_compressed(O/'east-common-landmark53-private.npz',position=np.concatenate(allpos).astype('float32'),uv=np.concatenate(alluv).astype('float32'),triangles=np.concatenate(allfaces).astype('int32'))
# Gate source-specific old geometry only inside the actual landmark mask or aperture.
rgba=np.zeros((H,W,3),np.uint16);rgba[:,:,2]=np.uint16(np.clip(coverage,0,1)*65535);rgba[:,:,1]=sky_mask*65535;rgba[:,:,0]=np.uint16(np.clip(gate_depth/2200,0,1)*65535);cv2.imwrite(str(O/'east-common-landmark-mask53-private.png'),rgba)
rep={'landmarks':reports,'limits':'Both 53 and77 are training cameras. One fixed physical plane per exposed upper silhouette; lower portions and complete curved structure not inferred. Training silhouette overlap is not independent validation.'}
(O/'east-common-landmark-planes-public.json').write_text(json.dumps(rep,indent=2));print(reports)
