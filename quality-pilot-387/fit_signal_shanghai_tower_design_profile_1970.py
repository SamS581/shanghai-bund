"""Geometry-only physical Shanghai Tower shape trial. The architect's ICBEST
paper Figures 3/4 supply a rounded triangular twisted profile and 55.86%
scale at 605 m relative to 45 m. The shape below is our own approximate
parametric representation, not a copying of the proprietary drawing.
Source training silhouettes fit geographic center, radius and azimuth.
Whole-photo reserves not used."""
import numpy as np,cv2,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
rows=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88];validation={50,71,83}
center0=np.array([1471.,475.]);H0=632.;YMIN,YMAX=203,371
obs=[]
for i in rows:
 im,_=load(i);mask=skyline_mask(im);w=np.array([center0[0],350,center0[1]]);co=(w-C[i])@A.T;xc=float(co[0]/co[2]*F+cx-.5)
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
 return np.r_[e[~test].ravel(),(q[:2]-center0)*.035,(q[2]-48)*.08,(q[4]-.10)*12]
fit=[]
for sign in [-1,1]:
 for phi in np.linspace(-np.pi,np.pi,7,endpoint=False):
  q=np.r_[center0,48.,phi,.10];lo=np.r_[center0-65,30.,-2*np.pi,.025];hi=np.r_[center0+65,84.,2*np.pi,.20]
  r=least_squares(lambda p:residual(p,sign),q,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=90)
  fit.append((r.cost,np.r_[r.x,sign]))
fit.sort(key=lambda q:q[0]);p=fit[0][1];pr=pred(p);e=np.abs(pr-target)
print('fit',p,'train',e[~test].mean(),'test',e[test].mean(),flush=True)
per=[]
for i in rows:
 sel=idx==i
 if sel.any():per.append({'row':i,'validation':i in validation,'edgeSamples':int(sel.sum()),'meanAbsEdgeErrorPx':float(e[sel].mean())})
report={'source':'Gensler, Shanghai Tower Façade Design Process, 2010 ICBEST, Figs 3–4 (geometry reference only): https://www.gensler.com/uploads/document/242/file/Shanghai_Tower_Facade_Design_Process_11_10_2011.pdf','approximateProfile':'original radial rounded triangle with one notch, exponential scale .5586 and signed 120-degree twist from 45m to 605m; top/crown separate inference','fitParameters':{'centerXZ':p[:2].tolist(),'radiusAt45M':float(p[2]),'orientationRad':float(p[3]),'triangleAmplitude':float(p[4]),'twistSign':float(p[5])},'trainingEdgeMAE':float(e[~test].mean()),'validationEdgeMAE':float(e[test].mean()),'rows':per,'limits':'Photo masks from source sky-connected segmentation. Visible upper side contours only, no independent whole reserve fitting; crown and lower occlusion require separate review. Not final production geometry.'}
(O/'east-shanghai-tower-profile-fit-public.json').write_text(json.dumps(report,indent=2));np.savez_compressed(O/'east-shanghai-tower-profile-fit-private.npz',p=p,obs=ob,pred=pr)
# Geometry-only overlay on actual source, not a photorealism render.
from PIL import Image,ImageDraw
out=Image.new('RGB',(720,430),'white');d=ImageDraw.Draw(out)
for k,i in enumerate([53,50,77,83]):
 im,_=load(i);sel=idx==i;x0=int(target[sel].min()-22);x1=int(target[sel].max()+22);y0=165;y1=390
 tile=Image.fromarray(im[:,:,::-1]).crop((x0,y0,x1,y1));D=ImageDraw.Draw(tile)
 for y,lr,t in zip(ys[sel],pr[sel],target[sel]):
  for x in lr:D.point((int(x-x0),int(y-y0)),fill='lime')
  for x in t:D.point((int(x-x0),int(y-y0)),fill='red')
 tile=tile.resize((int(tile.width*1.55),int(tile.height*1.55)))
 out.paste(tile,(k*180+(180-tile.width)//2,28));d.text((k*180+5,5),f'row{i} '+('validation'if i in validation else 'training'),fill='black')
out.save(O/'east-shanghai-tower-design-overlay-private.jpg',quality=92)
