"""Refine object-wide physical facade planes directly against calibrated
multi-camera image correspondences, not noisy triangulated depths. Reserve four
complete photos remain unused; training camera-pair groups 50/71/83 are kept
out of plane fitting to validate the direct alignment.
"""
import numpy as np,cv2,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,W,H,F,cx,cy
specs={53:{'Shanghai-Tower':(877,174,929,390),'Oriental-Pearl':(309,215,350,470),'SWFC':(814,300,859,388),'green-high':(584,363,653,432),'bright-green':(668,385,718,530),'gold-building':(740,367,801,530)},77:{'Shanghai-Tower':(824,175,872,390),'Oriental-Pearl':(238,220,282,465),'SWFC':(777,304,814,388),'green-high':(523,368,577,430),'bright-green':(587,391,635,529),'gold-building':(651,370,712,529)}}
apertures={53:np.array([[831,324],[847,317],[843,332],[834,335]],np.int32),77:np.array([[785,327],[803,321],[799,335],[786,338]],np.int32)}
origin=C[53];Cam=(C-origin)@A.T
pairs=np.load(O/'east-training-triangulation-private.npz');rows=pairs['pairKeypoints'][:,:2];pts=pairs['observations'][:,:4].reshape(-1,2,2);cloud=(pairs['world']-origin)@A.T
def mask(i,name):
 x0,y0,x1,y1=specs[i][name];r=np.load(O/f'dense-ref{i}-private.npz')['skyline'];out=np.zeros((H,W),np.uint8);out[y0:y1,x0:x1]=r[y0:y1,x0:x1]
 if name=='SWFC':cv2.fillConvexPoly(out,apertures[i],0)
 return out.astype(bool)
reports=[];allpos=[];alluv=[];alltri=[];offset=0;coverage=np.zeros((H,W),np.float32);depthmask=np.zeros((H,W),np.float32);sky=np.zeros((H,W),bool)
for name in specs[53]:
 select=np.zeros(len(rows),bool)
 for i in specs:
  for side in [0,1]:
   p=pts[:,side]/2;m=mask(i,name);x,y=np.rint(p).astype(int).T;ok=(x>=0)&(x<W)&(y>=0)&(y<H)
   q=np.zeros(len(rows),bool);q[ok]=m[y[ok],x[ok]];select|=(rows[:,side]==i)&q
 R=rows[select];Q=pts[select];V=cloud[select]
 if len(R)<15:continue
 train=~np.isin(R,[50,71,83]).any(axis=1);test=~train
 assert test.sum()>=3 and train.sum()>=12,(name,train.sum(),test.sum())
 xc,yc=np.median(V[train,:2],axis=0);zmed=np.median(V[train,2]);B=np.c_[(V[train,0]-xc)/100,(V[train,1]-yc)/150,np.ones(train.sum())]
 old=least_squares(lambda a:B@a-V[train,2],[0,0,zmed],loss='soft_l1',f_scale=25,bounds=([-190,-90,zmed*.75],[190,90,zmed*1.25])).x
 # Camera projections share A, exact physical world coordinates. Native crop 2400 f1350.
 P0=(Q[:,0]+.5-np.array([2*cx,2*cy]))/(2*F);rays=np.c_[P0,np.ones(len(P0))]
 def prediction(a):
  o=Cam[R[:,0]];tt=(a[2]+a[0]*(o[:,0]-xc)/100+a[1]*(o[:,1]-yc)/150-o[:,2])/(1-a[0]*rays[:,0]/100-a[1]*rays[:,1]/150)
  world=o+tt[:,None]*rays;j=world-Cam[R[:,1]];return j[:,:2]/j[:,2,None]*(2*F)+[2*cx-.5,2*cy-.5]
 def residual(a):return (prediction(a)-Q[:,1])
 new=least_squares(lambda a:np.r_[residual(a)[train].ravel(),.012*a[0],.02*a[1]],old,loss='cauchy',f_scale=2.7,bounds=([-190,-90,zmed*.75],[190,90,zmed*1.25]),max_nfev=100).x
 pre=np.linalg.norm(residual(old),axis=1);post=np.linalg.norm(residual(new),axis=1)
 # choose only validated within training camera-pair grouping; no whole reserve consulted.
 a=new if np.median(post[test])<np.median(pre[test]) else old
 m=mask(53,name);yy,xx=np.nonzero(m);rx=(xx+.5-cx)/F;ry=(yy+.5-cy)/F
 depth=(a[2]-a[0]*xc/100-a[1]*yc/150)/(1-a[0]*rx/100-a[1]*ry/150)
 valid=(depth>320)&(depth<2100);xx,yy,depth=xx[valid],yy[valid],depth[valid]
 P=np.c_[(xx+.5-cx)*depth/F,(yy+.5-cy)*depth/F,depth]@A+origin
 uv=np.c_[(xx+.5)/W,1-(yy+.5)/H]
 v=(P-C[77])@A.T;xy=v[:,:2]/v[:,2,None]*F+[cx-.5,cy-.5];sx,sy=np.rint(xy).astype(int).T;ok=(sx>=0)&(sx<W)&(sy>=0)&(sy<H);img=np.zeros((H,W),np.uint8);img[sy[ok],sx[ok]]=1;img=cv2.morphologyEx(img,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(bool);tgt=mask(77,name)
 bb=specs[77][name];cmp=np.zeros((H,W),bool);cmp[bb[1]:bb[3],bb[0]:bb[2]]=True;iou=(img&tgt&cmp).sum()/max(1,((img|tgt)&cmp).sum())
 # For thin Pearl structure, silhouette agreement must be strong even if sparse features fit.
 qual=iou>=.70
 vid=np.full((H,W),-1,np.int32);vid[yy,xx]=np.arange(len(xx),dtype=np.int32);p=vid[:-1,:-1];q=vid[:-1,1:];t=vid[1:,:-1];u=vid[1:,1:]
 tri=np.concatenate([np.stack([p,t,q],2).reshape(-1,3),np.stack([q,t,u],2).reshape(-1,3)]);tri=tri[np.all(tri>=0,axis=1)]
 # Record result before selecting for visual trial.
 reports.append({'landmark':name,'fitPairCount':int(train.sum()),'validationPairCount':int(test.sum()),'trainMedianPixelsBefore':float(np.median(pre[train])),'trainMedianPixelsAfter':float(np.median(post[train])),'validationMedianPixelsBefore':float(np.median(pre[test])),'validationMedianPixelsAfter':float(np.median(post[test])),'directPlaneSelected':bool(np.array_equal(a,new)),'training77MaskIoU':float(iou),'selectedForTrial':bool(qual),'vertices':len(P),'triangles':len(tri)})
 if not qual:continue
 allpos.append(P);alluv.append(uv);alltri.append(tri+offset);offset+=len(P)
 x0,y0,x1,y1=specs[53][name];roi=np.zeros((H,W),bool);roi[y0:y1,x0:x1]=True;coverage[yy,xx]=np.maximum(coverage[yy,xx],np.clip((y1-yy)/15,0,1));depthmask[yy,xx]=depth
 sm=roi&cv2.dilate(m.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)&~m
 if name=='SWFC':
  hm=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(hm,apertures[53],1);sm|=hm.astype(bool)
 sy,sx=np.nonzero(sm);rrx=(sx+.5-cx)/F;rry=(sy+.5-cy)/F;sd=(a[2]-a[0]*xc/100-a[1]*yc/150)/(1-a[0]*rrx/100-a[1]*rry/150)
 depthmask[sy,sx]=sd;sky[sy,sx]=True
np.savez_compressed(O/'east-direct-landmark53-private.npz',position=np.concatenate(allpos).astype('float32'),uv=np.concatenate(alluv).astype('float32'),triangles=np.concatenate(alltri).astype('int32'))
rgba=np.zeros((H,W,3),np.uint16);rgba[:,:,2]=np.uint16(np.clip(coverage,0,1)*65535);rgba[:,:,1]=sky*65535;rgba[:,:,0]=np.uint16(np.clip(depthmask/2200,0,1)*65535)
cv2.imwrite(str(O/'east-direct-landmark-mask53-private.png'),rgba)
(O/'east-direct-landmark-planes-public.json').write_text(json.dumps({'limits':'Native feature reprojection fit; whole prior/final reserve photos excluded. Training camera pairs involving rows50/71/83 reserved within training data; selection uses only these and training77 silhouette. Actual external reserve renders pending.','landmarks':reports},indent=2))
for t in reports:print(t['landmark'],t['fitPairCount'],t['validationPairCount'],round(t['validationMedianPixelsBefore'],2),round(t['validationMedianPixelsAfter'],2),round(t['training77MaskIoU'],3),t['selectedForTrial'])
