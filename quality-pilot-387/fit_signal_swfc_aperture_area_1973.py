"""Fit the actual projected through-portal area in addition to its edges.
The previous crop test showed a triangular, too-occluded passage; adjust the
upper diagonal taper and portal size jointly from prior training images,
with the known 492m height fixed. No final reserve image is read.""" 
import cv2,numpy as np,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy
D=np.load(O/'east-swfc-design-fit-private.npz');S=D['sides'];Q=D['roof'];H=D['holes'];oldp=D['outer'];oldq=D['portal'];validation={50,71,83};center0=np.array([1660.,344.]);si=S[:,0].astype(int);qi=Q[:,0].astype(int);hi=H[:,0].astype(int);st=np.isin(si,list(validation));qt=np.isin(qi,list(validation));ht=np.isin(hi,list(validation))
def kfun(p,h):
 base=p[4]+(p[3]-p[4])*(1-np.clip(h/492,0,1)**p[5]);t=np.clip((h-382)/75,0,1);t=t*t*(3-2*t)
 return np.maximum(1.0,base*(1-(1-p[6])*t))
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

def holepred2(p,q):
 low,high,bottomW,topW,offset=q;ca,sa=np.cos(p[2]),np.sin(p[2]);u=np.array([offset-bottomW/2,offset+bottomW/2,offset+topW/2,offset-topW/2]);y=np.array([low,low,high,high]);k=kfun(p,y);polys=[]
 for sign in [-1,1]:
  v=sign*k;X=p[0]+u*ca-v*sa;Z=p[1]+u*sa+v*ca;P=np.c_[X,y,Z];pix=proj(np.broadcast_to(P,(len(hi),4,3)),hi);polys.append(pix)
 out=[];shapes=[]
 for a,b in zip(*polys):
  area,poly=cv2.intersectConvexConvex(np.float32(a),np.float32(b))
  if poly is None or area<1:out.append([0,0,0,0,0,0,0]);shapes.append([]);continue
  t=poly[:,0];x,y=t[:,0],t[:,1];m=cv2.moments(t)
  xc=m['m10']/m['m00']if abs(m['m00'])>1e-5 else x.mean();yc=m['m01']/m['m00']if abs(m['m00'])>1e-5 else y.mean()
  out.append([x.min(),x.max(),y.min(),y.max(),xc,yc,float(area)]);shapes.append(t.tolist())
 return np.array(out),shapes
def residual(q):
 p=q[:7];a=q[7:];side=sidepred(p)-S[:,2:];roof=roofpred(p)-Q[:,2];hp,_=holepred2(p,a);e=hp[:,:6]-H[:,1:7];ar=np.sqrt(np.maximum(hp[:,6],0))-np.sqrt(H[:,7])
 # Physical clearance for both openings inside the long-face width.
 bw,tw=a[2:4];klo,khi=kfun(p,np.array(a[:2]));clear=np.maximum([bw/2+abs(a[4])-(p[3]-klo-.6),tw/2+abs(a[4])-(p[3]-khi-.6)],0)
 return np.r_[side[~st].ravel(),roof[~qt]*1.2,(e[~ht]*[.9,.9,1.,1.,1.15,1.15]).ravel(),ar[~ht]*2.7,clear*5,(p[:2]-oldp[:2])*.025,(p[3]-41)*.08,(a[2]-30)*.06,(a[3]-50)*.06]
lo=np.r_[oldp[:2]-42,oldp[2]-.45,32,1,.5,.23,410,454,15,30,-13];upper=np.r_[oldp[:2]+42,oldp[2]+.45,49,12,4.9,1,449,482,46,67,13]
fits=[]
for sf in [.28,.5,.72,1.]:
 q=np.r_[oldp,sf,oldq];r=least_squares(residual,q,bounds=(lo,upper),loss='soft_l1',f_scale=1.7,max_nfev=130,diff_step=.0005);fits.append((r.cost,r.x))
fits.sort(key=lambda t:t[0]);q=fits[0][1];p=q[:7];a=q[7:];hp,polys=holepred2(p,a);oldHp,_=holepred2(np.r_[oldp,1.],oldq)
e=abs(sidepred(p)-S[:,2:]);roof=abs(roofpred(p)-Q[:,2]);eh=abs(hp[:,:6]-H[:,1:7]);ar=abs(hp[:,6]-H[:,7]);oldAr=abs(oldHp[:,6]-H[:,7]);rep={'outerFit':p.tolist(),'apertureFit':a.tolist(),'upperThicknessFactor':float(p[6]),'sideTrainingMAE':float(e[~st].mean()),'sideValidationMAE':float(e[st].mean()),'roofValidationMAE':float(roof[qt].mean()),'portalValidationRegionMAE':float(eh[ht].mean()),'portalTrainingAreaMAE':float(ar[~ht].mean()),'portalValidationAreaMAE':float(ar[ht].mean()),'earlierPortalValidationAreaMAE':float(oldAr[ht].mean()),'portalValidationPredictedAreas':hp[ht,6].tolist(),'actualValidationAreas':H[ht,7].tolist(),'limits':'Training-source contour area and physically clear portal fitted with adjusted upper taper, not surveyed structural dimensions. Original prior outer design retained below 382m. Three source-camera validation and untouched whole-photo reserves.'}
print(rep,flush=True);(O/'east-swfc-aperture-area-fit-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(O/'east-swfc-aperture-area-fit-private.npz',outer=p,portal=a,sides=S,roof=Q,holes=H,sidePred=sidepred(p),roofPred=roofpred(p),holePred=hp)
(O/'east-swfc-aperture-polygon-private.json').write_text(json.dumps({'rows':hi.tolist(),'polygons':polys}))
