"""Fit an inferred cut-back crown using real training-image roof points, preserving architectural height and design profile."""
import numpy as np,cv2,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
rows=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88];validation={50,71,83}
center0=np.array([1471.,475.]);H0=632.;YMIN,YMAX=203,371
obs=[];roofObs=[]
for i in rows:
 im,_=load(i);mask=skyline_mask(im);w=np.array([center0[0],350,center0[1]]);co=(w-C[i])@A.T;xc=float(co[0]/co[2]*F+cx-.5)
 # Highest visible connected part of the same actual tower, no new
 # reserve fit. Require connection to tower near y=210 within expected band.
 l=max(0,int(xc-55));r=min(mask.shape[1],int(xc+55));topMask=np.uint8(mask[140:222,l:r])
 N,labels,stats,cent=cv2.connectedComponentsWithStats(topMask)
 label=labels[71,int(np.clip(xc-l,0,r-l-1))]
 if label==0:
  cand=[v for v in range(1,N) if stats[v,cv2.CC_STAT_AREA]>100 and stats[v,cv2.CC_STAT_TOP]+stats[v,cv2.CC_STAT_HEIGHT]>70]
  if cand:label=max(cand,key=lambda v:stats[v,cv2.CC_STAT_AREA])
 if label:
  yy,xx=np.where(labels==label);low=int(yy.min());near=xx[yy<=low+2];roofObs.append((i,float(np.median(near)+l),float(low+140)))
 # Real tower edges from the sky-connected silhouette, near expected center.
 # At this height the landmark is separated from its neighbors.
 for y in range(YMIN,YMAX+1,7):
  # restrict to actual dark building contiguous with expected center; retain
  # only sufficiently narrow segments and robust row agreement.
  bands=[]
  for yy in [y-1,y,y+1]:
   a=mask[yy].astype(np.int8);runs=np.flatnonzero(np.diff(np.r_[0,a,0])!=0).reshape(-1,2)
   options=[(l,r-1)for l,r in runs if 17<=r-l<=95 and l-5<=xc<=r+5]
   if options:bands.append(min(options,key=lambda q:abs((q[0]+q[1])/2-xc)))
  if len(bands)<2:continue
  L,R=np.median(bands,axis=0)
  if abs((L+R)/2-xc)>18:continue
  obs.append((i,y,float(L),float(R)))
print('silhouette samples',len(obs),{i:sum(q[0]==i for q in obs)for i in rows},flush=True)
ob=np.array(obs);idx=ob[:,0].astype(int);ys=ob[:,1];target=ob[:,2:];test=np.isin(idx,list(validation));assert test.sum()>35
theta=np.arange(120)/120*2*np.pi;cos3=np.cos(3*theta);notch=np.exp(-.5*(np.angle(np.exp(1j*(theta+2*np.pi/3)))/.095)**2)
def profile(p,h):
 # radius at 45 m, then exponential scaling dictated by Figure 4.
 # 120° twist at 605 relative to reference 45m; sign observed from scene.
 scale=.5586**np.clip((h-45)/560.,-.081,1.05);ang=theta[None,:]+p[3]+p[5]*2*np.pi/3*np.clip((h-45)/560.,-.081,1.05)
 radius=p[2]*(1+p[4]*cos3-.075*notch)*scale
 return p[0]+radius*np.cos(ang),p[1]+radius*np.sin(ang)
def pred(p):
 co=C[idx];h=np.tile((cy-ys-.5)*1100/F+co[:,1],(len(theta),1)).T
 for _ in range(5):
  X,Z=profile(p,h);dep=(X-co[:,0,None])*A[2,0]+(h-co[:,1,None])*A[2,1]+(Z-co[:,2,None])*A[2,2]
  h=co[:,1,None]+(cy-ys[:,None]-.5)*dep/F
 X,Z=profile(p,h);dep=(X-co[:,0,None])*A[2,0]+(h-co[:,1,None])*A[2,1]+(Z-co[:,2,None])*A[2,2]
 xp=((X-co[:,0,None])*A[0,0]+(h-co[:,1,None])*A[0,1]+(Z-co[:,2,None])*A[0,2])*F/dep+cx-.5
 return np.c_[xp.min(1),xp.max(1)]
def residual(q,sgn):
 p=np.r_[q,sgn];e=pred(p)-target
 return np.r_[e[~test].ravel(),(q[:2]-center0)*.025,(q[2]-48)*.06,(q[4]-.10)*10]

roof=np.array(roofObs);ri=roof[:,0].astype(int);rtest=np.isin(ri,list(validation))
def roofpred(p):
 # Cut-back crown from 605 m to 632 m. This parametric shape is an
 # inferred approximation to the built crown, constrained by photo roofline.
 height=605+27*(.5+.5*np.cos(theta-p[6]))**.55
 X,Z=profile(p,height[None,:]);P=np.c_[X.ravel(),height,Z.ravel()]
 cp=(P[None,:,:]-C[ri,None,:])@A.T
 pix=cp[:,:,:2]/cp[:,:,2,None]*F+[cx-.5,cy-.5]
 yy=pix[:,:,1];ym=yy.min(1);x=[]
 for j in range(len(ri)):x.append(float(np.mean(pix[j,yy[j]<ym[j]+1.5,0])))
 return np.c_[x,ym]
def residual2(q,sign):
 p=np.r_[q[:5],sign,q[5]];e=pred(p)-target;re=roofpred(p)-roof[:,1:]
 return np.r_[e[~test].ravel(),(re[~rtest]*[1.0,2.5]).ravel(),(q[:2]-center0)*.02,(q[2]-48)*.06,(q[4]-.10)*10]
print('roof obs',roof.tolist(),flush=True)
initial=np.load(O/'east-shanghai-tower-profile-fit-private.npz')['p'];fits=[]
for sign in [-1,1]:
 for phi in np.linspace(-np.pi,np.pi,6,endpoint=False):
  q=np.r_[initial[:5],phi];lo=np.r_[center0-65,30.,-2*np.pi,.025,-2*np.pi];hi=np.r_[center0+65,84.,2*np.pi,.20,2*np.pi]
  r=least_squares(lambda p:residual2(p,sign),q,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=80);fits.append((r.cost,np.r_[r.x[:5],sign,r.x[5]]))
fits.sort(key=lambda q:q[0]);p=fits[0][1];pr=pred(p);ro=roofpred(p);e=np.abs(pr-target);re=np.linalg.norm(ro-roof[:,1:],axis=1)
print('CROWN fit',p,'train edge',e[~test].mean(),'validation edge',e[test].mean(),'roof train',re[~rtest].mean(),'roof validation',re[rtest].mean(),flush=True)
rep={'fitParameters':p.tolist(),'trainingSideMAE':float(e[~test].mean()),'validationSideMAE':float(e[test].mean()),'trainingRoofMedianPx':float(np.median(re[~rtest])),'validationRoofMedianPx':float(np.median(re[rtest])),'trainingRoofRows':ri[~rtest].tolist(),'validationRoofRows':ri[rtest].tolist(),'limits':'Architectural height and taper reference, approximately cut-back crown shape, actual image silhouette constraints. Separate training-photo validation; no whole-photo final reserve colors used.'}
(O/'east-shanghai-tower-crown-fit-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(O/'east-shanghai-tower-crown-fit-private.npz',p=p,obs=ob,pred=pr,roof=roof,roofPred=ro)
from PIL import Image,ImageDraw
out=Image.new('RGB',(720,430),'white');d=ImageDraw.Draw(out)
for k,i in enumerate([53,50,77,83]):
 im,_=load(i);sel=idx==i;x0=int(target[sel].min()-22);x1=int(target[sel].max()+22);y0=165;y1=390
 tile=Image.fromarray(im[:,:,::-1]).crop((x0,y0,x1,y1));D=ImageDraw.Draw(tile)
 for y,lr,t in zip(ys[sel],pr[sel],target[sel]):
  for x in lr:D.point((int(x-x0),int(y-y0)),fill='lime')
  for x in t:D.point((int(x-x0),int(y-y0)),fill='red')
 for j in np.where(ri==i)[0]:
  x,y=ro[j]-[x0,y0];D.ellipse((x-2,y-2,x+2,y+2),outline='lime')
 tile=tile.resize((int(tile.width*1.55),int(tile.height*1.55)));out.paste(tile,(k*180+(180-tile.width)//2,28));d.text((k*180+5,5),f'row{i} '+('validation'if i in validation else 'training'),fill='black')
out.save(O/'east-shanghai-tower-crown-overlay-private.jpg',quality=92)
