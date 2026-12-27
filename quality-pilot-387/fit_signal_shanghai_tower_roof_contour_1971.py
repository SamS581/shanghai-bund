"""Infer the crown's complete visible photo contour, not only its highest
pixel. Architect height max remains 632 m; approximate outer crown profile
may terminate above the internal 605 m reference. Other shape unchanged."""
import numpy as np,cv2,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
D=np.load(O/'east-shanghai-tower-crown-fit-private.npz');p=D['p'];rows=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88];validation={50,71,83}
T=np.linspace(0,2*np.pi,257);roofObs=[]
for i in rows:
 im,_=load(i);mask=skyline_mask(im);co=(np.array([p[0],350,p[1]])-C[i])@A.T;xc=float(co[0]/co[2]*F+cx-.5)
 l=max(0,int(xc-45));r=min(mask.shape[1],int(xc+45));m=np.uint8(mask[135:225,l:r]);N,lab,stats,cen=cv2.connectedComponentsWithStats(m)
 k=lab[75,int(np.clip(xc-l,0,r-l-1))]
 if k==0:
  opts=[j for j in range(1,N)if stats[j,cv2.CC_STAT_AREA]>250 and stats[j,cv2.CC_STAT_TOP]+stats[j,cv2.CC_STAT_HEIGHT]>75]
  if not opts:continue
  k=max(opts,key=lambda j:stats[j,cv2.CC_STAT_AREA])
 q=lab==k;xs=np.flatnonzero(q[68]);
 if len(xs)<12:continue
 for t in np.linspace(.10,.90,9):
  x=int(np.quantile(xs,t));yy=np.flatnonzero(q[:,x]);
  if len(yy)and yy.min()<68:roofObs.append([i,x+l,yy.min()+135])
OQ=np.array(roofObs);ridx=OQ[:,0].astype(int);test=np.isin(ridx,list(validation));print('roof contours',len(OQ),int(test.sum()),flush=True)
def surface(theta,h):
 scale=.5586**np.clip((h-45)/560,-.081,1.05);angle=theta+p[3]+p[5]*2*np.pi/3*np.clip((h-45)/560,-.081,1.05)
 notch=np.exp(-.5*(np.angle(np.exp(1j*(theta+2*np.pi/3)))/.095)**2)
 rad=p[2]*(1+p[4]*np.cos(3*theta)-.075*notch)*scale
 return np.c_[p[0]+rad*np.cos(angle),h,p[1]+rad*np.sin(angle)]
def height(q):
 shape=np.cos(T-q[0])+q[1]*np.cos(2*T)+q[2]*np.sin(2*T)+q[3]*np.cos(3*T)+q[4]*np.sin(3*T)
 shape=(shape-shape.min())/max(shape.max()-shape.min(),1e-8)
 return q[5]+(632-q[5])*shape
def predict(q):
 P=surface(T,height(q));obs=OQ;co=(P[None]-C[ridx,None])@A.T;xy=co[:,:,:2]/co[:,:,2,None]*F+[cx-.5,cy-.5]
 x0=xy[:,:-1,0];x1=xy[:,1:,0];y0=xy[:,:-1,1];y1=xy[:,1:,1];xx=obs[:,1,None]
 den=x1-x0;u=(xx-x0)/np.where(abs(den)<1e-8,1e-8,den);valid=(u>=0)&(u<=1)
 yy=y0+(y1-y0)*u;res=np.min(np.where(valid,yy,np.inf),axis=1)
 # Penalize observed outer contour samples outside projected ring.
 bad=~np.isfinite(res)
 near=np.argmin(abs(xy[:,:,0]-xx),axis=1);dist=abs(xy[np.arange(len(near)),near,0]-obs[:,1]);fallback=xy[np.arange(len(near)),near,1]+2*np.minimum(dist,25)
 return np.where(bad,fallback,res)
def objective(q):
 pred=predict(q);e=pred-OQ[:,2];return np.r_[e[~test],q[1:5]*1.5,(q[5]-611)*.06]
fits=[]
for th in np.linspace(-np.pi,np.pi,8,endpoint=False):
 q=np.r_[th,0,0,0,0,611];lo=np.r_[-2*np.pi,[-.7]*4,605];hi=np.r_[2*np.pi,[.7]*4,626]
 r=least_squares(objective,q,bounds=(lo,hi),loss='soft_l1',f_scale=1.6,max_nfev=110);fits.append((r.cost,r.x))
fits.sort(key=lambda t:t[0]);q=fits[0][1];pred=predict(q);e=abs(pred-OQ[:,2]);report={'crownParameters':q.tolist(),'roofMinHeightM':float(q[5]),'roofMaxHeightM':632,'trainingContourMAE':float(e[~test].mean()),'validationContourMAE':float(e[test].mean()),'trainingContourSamples':int((~test).sum()),'validationContourSamples':int(test.sum()),'limits':'Full native upper roof source contour, actual masks from training photos; final whole reserves not used. Approximate crown geometry inferred, not a surveyed CAD model.'}
print(report,flush=True);(O/'east-shanghai-tower-roof-contour-public.json').write_text(json.dumps(report,indent=2));np.savez_compressed(O/'east-shanghai-tower-roof-contour-private.npz',p=p,crown=q,obs=OQ,pred=pred)
