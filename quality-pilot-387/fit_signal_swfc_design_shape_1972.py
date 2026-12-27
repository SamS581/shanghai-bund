"""Approximate SWFC physical design geometry from architect/owner facts and the
calibrated native source skyline. A 58m square prism becomes a six-sided plan
via tapering a diagonal pair; the built height is 492m. The actual opening is
fit to visible source-photo sky portal masks, not assumed from an earlier
circular design. Three training-group cameras excluded from fit."""
import numpy as np,cv2,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
rows=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88];validation={50,71,83};center0=np.array([1660.,344.]);height=492.;sides=[];roofData=[];holeData=[]
for i in rows:
 im,_=load(i);sk=skyline_mask(im);co=(np.array([*center0[:1],350,center0[1]])-C[i])@A.T;xc=float(co[0]/co[2]*F+cx-.5)
 l=max(0,int(xc-38));r=min(1200,int(xc+38));m=np.uint8(sk[270:375,l:r]);n,lab,stats,cen=cv2.connectedComponentsWithStats(m);label=lab[80,int(np.clip(xc-l,0,r-l-1))]
 if not label:
  opts=[k for k in range(1,n)if stats[k,cv2.CC_STAT_AREA]>180 and stats[k,cv2.CC_STAT_TOP]+stats[k,cv2.CC_STAT_HEIGHT]>75]
  if not opts:continue
  label=max(opts,key=lambda k:stats[k,cv2.CC_STAT_AREA])
 region=lab==label;outer=np.zeros((700,1200),np.uint8);outer[270:375,l:r]=region
 # Fill enclosed sky portal to recover structural outer silhouette.
 cnt,_=cv2.findContours(np.uint8(region),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 if not cnt:continue
 filled=np.zeros_like(m);cv2.drawContours(filled,[max(cnt,key=cv2.contourArea)],-1,255,-1);outer[270:375,l:r]=filled
 for y in [330,338,346,354,362,370]:
  xx=np.flatnonzero(outer[y]>0)
  if 14<len(xx)<75:sides.append([i,y,float(xx.min()),float(xx.max())])
 baseX=np.flatnonzero(outer[347]>0)
 if len(baseX)>15:
  for t in np.linspace(.12,.88,7):
   x=int(np.quantile(baseX,t));ys=np.flatnonzero(outer[:,x]>0)
   if len(ys)and 285<ys.min()<341:roofData.append([i,x,int(ys.min())])
 # Independent actual sky color around portal, eroded outer structure mask
 # to avoid the external background; aperture may contain direct sky.
 labimg=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(float);screen=np.zeros((700,1200),np.uint8);inner=cv2.erode(outer,np.ones((3,3),np.uint8))>0
 for y in range(307,350):
  xx=np.arange(1200);near=(~sk[y])&(abs(xx-xc)>35)&(abs(xx-xc)<95)
  if near.sum()<3:continue
  ref=np.median(labimg[y,near],axis=0);delta=np.linalg.norm(labimg[y]-ref,axis=1)
  screen[y]=(inner[y]&(delta<23)).astype(np.uint8)*255
 N,labs,stats,ct=cv2.connectedComponentsWithStats(screen)
 opts=[k for k in range(1,N) if 25<=stats[k,cv2.CC_STAT_AREA]<=650 and 7<=stats[k,cv2.CC_STAT_WIDTH]<=45 and 5<=stats[k,cv2.CC_STAT_HEIGHT]<=30]
 if opts:
  k=max(opts,key=lambda k:stats[k,cv2.CC_STAT_AREA]);yy,xx=np.where(labs==k);holeData.append([i,float(xx.min()),float(xx.max()),float(yy.min()),float(yy.max()),float(xx.mean()),float(yy.mean()),int(len(xx))])
 print('source',i,len(baseX),'hole',holeData[-1] if holeData and holeData[-1][0]==i else None,flush=True)
S=np.array(sides);Q=np.array(roofData);H=np.array(holeData);assert len(S)>40 and len(Q)>50 and len(H)>8
si=S[:,0].astype(int);qi=Q[:,0].astype(int);hi=H[:,0].astype(int);st=np.isin(si,list(validation));qt=np.isin(qi,list(validation));ht=np.isin(hi,list(validation))
# d = half diagonal of 58 m square at base; k converges toward a thin
# diagonal crest. This is an original simplified arc intersection model.
def kfun(p,h):return p[4]+(p[3]-p[4])*(1-np.clip(h/492,0,1)**p[5])
def profile(p,h):
 k=kfun(p,h);d=p[3];u=np.array([np.ones_like(k)*d,d-k,-d+k,np.ones_like(k)*-d,-d+k,d-k]).T;v=np.array([np.zeros_like(k),k,k,np.zeros_like(k),-k,-k]).T
 ca,sa=np.cos(p[2]),np.sin(p[2]);x=p[0]+u*ca-v*sa;z=p[1]+u*sa+v*ca
 return x,z
def proj(P,idx):
 co=(P-C[idx,None])@A.T
 return co[:,:,:2]/co[:,:,2,None]*F+[cx-.5,cy-.5]
def sidepred(p):
 hh=C[si,1]+(cy-S[:,1]-.5)*1400/F
 h=np.tile(hh[:,None],(1,6))
 # Per cross-section vertex depth differs; dual iteration with per-vertex k.
 for _ in range(5):
  k=kfun(p,h);d=p[3]
  u=np.c_[np.full(len(h),d),d-k[:,1],-d+k[:,2],np.full(len(h),-d),-d+k[:,4],d-k[:,5]]
  v=np.c_[np.zeros(len(h)),k[:,1],k[:,2],np.zeros(len(h)),-k[:,4],-k[:,5]]
  ca,sa=np.cos(p[2]),np.sin(p[2]);x=p[0]+u*ca-v*sa;z=p[1]+u*sa+v*ca
  co=(np.stack([x,h,z],axis=-1)-C[si,None])@A.T;h=C[si,1,None]+(cy-S[:,1,None]-.5)*co[:,:,2]/F
 pix=proj(np.stack([x,h,z],axis=-1),si)[:,:,0]
 return np.c_[pix.min(1),pix.max(1)]
def roofpred(p):
 x,z=profile(p,np.array([492.]));r=np.c_[x[0],np.full(6,492.),z[0]];r=np.r_[r,r[:1]]
 pix=proj(np.broadcast_to(r,(len(qi),7,3)),qi);xx=Q[:,1,None];x0=pix[:,:-1,0];x1=pix[:,1:,0];y0=pix[:,:-1,1];y1=pix[:,1:,1];den=x1-x0;t=(xx-x0)/np.where(abs(den)>1e-9,den,1e-9);ok=(t>=0)&(t<=1);yy=np.min(np.where(ok,y0+t*(y1-y0),np.inf),axis=1);closest=np.argmin(abs(pix[:,:,0]-xx),axis=1);ar=np.arange(len(qi));return np.where(np.isfinite(yy),yy,pix[ar,closest,1]+2*abs(pix[ar,closest,0]-Q[:,1]))
def outerres(p):
 e=sidepred(p)-S[:,2:];r=roofpred(p)-Q[:,2];return np.r_[e[~st].ravel(),r[~qt]*1.25,(p[:2]-center0)*.015,(p[3]-41)*.12]
fits=[]
for phi in np.linspace(-np.pi,np.pi,9,endpoint=False):
 q=np.r_[center0,phi,41,3.5,1.8];lo=np.r_[center0-90,-2*np.pi,32,1,.5];high=np.r_[center0+90,2*np.pi,49,11,4]
 f=least_squares(outerres,q,bounds=(lo,high),loss='soft_l1',f_scale=1.7,max_nfev=100);fits.append((f.cost,f.x))
fits.sort(key=lambda a:a[0]);p=fits[0][1];pred=sidepred(p);roof=roofpred(p)
# Portal is a hole through the thin diagonal axis. Intersection of the
# projected front/back trapezoids gives the actual visible opening.
def holepred(q):
 low,high,bottomW,topW,offset=q;ca,sa=np.cos(p[2]),np.sin(p[2]);u=np.array([offset-bottomW/2,offset+bottomW/2,offset+topW/2,offset-topW/2]);y=np.array([low,low,high,high]);k=kfun(p,y);polys=[]
 for sign in [-1,1]:
  v=sign*k;X=p[0]+u*ca-v*sa;Z=p[1]+u*sa+v*ca;P=np.c_[X,y,Z];pix=proj(np.broadcast_to(P,(len(hi),4,3)),hi);polys.append(pix)
 out=[]
 for a,b in zip(*polys):
  area,poly=cv2.intersectConvexConvex(np.float32(a),np.float32(b))
  if poly is None or area<1:out.append([0,0,0,0,0,0]);continue
  q=poly[:,0];x,y=q[:,0],q[:,1];out.append([x.min(),x.max(),y.min(),y.max(),x.mean(),y.mean()])
 return np.array(out)
def holeres(q):
 e=holepred(q)-H[:,1:7];return np.r_[e[~ht].ravel(),(q[0]-433)*.07,(q[1]-471)*.08,(q[2]-30)*.08,(q[3]-50)*.08,q[4]*.08]
fits2=[]
for u in [-8,0,8]:
 q=[432,470,28,50,u];f=least_squares(holeres,q,bounds=([410,454,15,30,-13],[449,482,46,67,13]),loss='soft_l1',f_scale=1.7,max_nfev=100,diff_step=.0008);fits2.append((f.cost,f.x))
fits2.sort(key=lambda a:a[0]);q=fits2[0][1];hp=holepred(q)
e=np.abs(pred-S[:,2:]);er=np.abs(roof-Q[:,2]);eh=np.abs(hp-H[:,1:7]);report={'sources':['https://www.kpf.com/project/shanghai-world-financial-center','https://www.mori.co.jp/en/press/release/the_shanghai_world_financial_c/','https://www.skyscraper.org/ten-tops/featured-buildings/'],'outerFit':p.tolist(),'apertureFit':[float(x)for x in q],'outerSideTrainingMAE':float(e[~st].mean()),'outerSideValidationMAE':float(e[st].mean()),'roofTrainingMAE':float(er[~qt].mean()),'roofValidationMAE':float(er[qt].mean()),'portalTrainingRegionMAE':float(eh[~ht].mean()),'portalValidationRegionMAE':float(eh[ht].mean()),'holeSourceRows':hi.tolist(),'limits':'Original approximate physical architecture; upper edges/portal inferred from actual source masks and fixed known 492m height. Automatic aperture masks and perspective corner assignment require visual review. Final whole-photo reserves excluded.'}
print(report,flush=True);(O/'east-swfc-design-fit-public.json').write_text(json.dumps(report,indent=2));np.savez_compressed(O/'east-swfc-design-fit-private.npz',outer=p,portal=q,sides=S,sidePred=pred,roof=Q,roofPred=roof,holes=H,holePred=hp)
