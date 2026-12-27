"""Native UV atlas on a registered mapped upper footprint preserving rounded/
irregular sides; self-occluded surfaces rejected by polygon-ray visibility.
The lower podium and unseen backside are inferred, not photographed geometry.
"""
import cv2,numpy as np,json
from scipy.ndimage import distance_transform_edt
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy
cv2.setNumThreads(4)
q=next(x for x in json.load(open(O/'east-registered-upper-footprints-public.json'))['objects'] if x['landmark']=='bright-green');fit=json.load(open(O/'east-bright-green-prism-fit-public.json'))
poly=np.array(q['transformedFootprintXZ']);edge=np.roll(poly,-1,axis=0)-poly;length=np.linalg.norm(edge,axis=1);cum=np.r_[0,np.cumsum(length)];per=cum[-1];area=np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1));normals=np.c_[edge[:,1],-edge[:,0]]/length[:,None]*np.sign(area)
bottom,top=q['visibleHeightRange'];W,H=1280,768;u=(np.arange(W)+.5)/W*per;ids=np.clip(np.searchsorted(cum,u,side='right')-1,0,len(poly)-1);frac=(u-cum[ids])/length[ids];xz=poly[ids]+edge[ids]*frac[:,None];N=normals[ids];height=top-(top-bottom)*(np.arange(H)+.5)/H;X,Y=np.meshgrid(np.arange(W),height);P=np.stack([np.broadcast_to(xz[:,0],(H,W)),Y,np.broadcast_to(xz[:,1],(H,W))],axis=2).reshape(-1,3)
rows=[v['row']for v in fit['observations']];allfaces=[]
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
for i in rows:
 camera=C[i,[0,2]];d=xz-camera;norm=d/np.linalg.norm(d,axis=1)[:,None];face=-np.sum(norm*N,axis=1)
 den=cross(d[:,None,:],edge[None,:,:]);den=np.where(abs(den)<1e-10,1e-10,den);delta=poly[None,:,:]-camera
 t=cross(delta,edge[None,:,:])/den;s=cross(delta,d[:,None,:])/den
 hit=(t>0)&(s>=-1e-5)&(s<=1+1e-5);nearest=np.where(hit,t,np.inf).min(1)
 face=np.where((nearest>.985)&(face>.12),face,0);allfaces.append(np.tile(face,H))
fac=np.stack(allfaces);potential=fac.max(0)>0;ix=np.flatnonzero(potential);P=P[ix];fac=fac[:,ix]
def sample(im,x,y):
 a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;ok=(a>=0)&(a<im.shape[1]-1)&(b>=0)&(b<im.shape[0]-1);a=np.clip(a,0,im.shape[1]-2);b=np.clip(b,0,im.shape[0]-2)
 return im[b,a]*(1-dx[:,None])*(1-dy[:,None])+im[b,a+1]*dx[:,None]*(1-dy[:,None])+im[b+1,a]*(1-dx[:,None])*dy[:,None]+im[b+1,a+1]*dx[:,None]*dy[:,None],ok
colors=[];valid=[]
for k,r in enumerate(fit['observations']):
 i=r['row'];im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));v=(P-C[i])@A.T;xy=v[:,:2]/v[:,2,None]*(2*F)+[2*cx-.5,2*cy-.5];c,ok=sample(im,xy[:,0],xy[:,1]);x,y=xy.T/2
 ok&=(fac[k]>.12)&(x>r['left']-2)&(x<r['right']+2)&(y>r['verticalTop']-2)&(y<r['verticalBottom']+2)
 hsv=cv2.cvtColor(np.uint8(np.clip(c,0,255)).reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3)
 ok&=((hsv[:,0]>=22)&(hsv[:,0]<=76)&(hsv[:,1]>25))|(hsv[:,2]<105)
 colors.append(c.astype('float32'));valid.append(ok)
c=np.stack(colors);v=np.stack(valid);med=np.nanmedian(np.where(v[:,:,None],c,np.nan),axis=0);default=np.array([83.,155.,140.],np.float32);med=np.where(np.isfinite(med),med,default)
dev=abs(c-med[None]).mean(2);agree=v&(dev<28);score=fac*3-dev*.025;score[~agree]=-1e6;best=score.argmax(0);cols=np.arange(len(ix));count=agree.sum(0);col=c[best,cols];col[count==0]=med[count==0]
img=np.tile(default,(H*W,1));img[ix]=col;im=img.reshape(H,W,3);observed=np.zeros(H*W,bool);observed[ix]=count>0;observed=observed.reshape(H,W);distance,near=distance_transform_edt(~observed,return_indices=True);fill=(~observed)&(distance<=30);im[fill]=im[near[0][fill],near[1][fill]]
# Unobserved facade uses inferred repeated horizontal panel material, not transferred photos.
unseen=(~observed)&~fill;band=.86+.14*np.cos(2*np.pi*Y[unseen]/3.6)**3;im[unseen]=default*band[:,None]
cv2.imwrite(str(O/'east-bright-green-footprint-consensus-private.png'),np.uint8(np.clip(im,0,255)))
groups=[[44,47,50,53],[56,59,62,65],[68,71,74],[77,80,83,86,88]];reports=[]
for g,rs in enumerate(groups):
 jj=np.array([rows.index(i)for i in rs]);cc=c[jj];vv=v[jj];gm=np.nanmedian(np.where(vv[:,:,None],cc,np.nan),axis=0);gm=np.where(np.isfinite(gm),gm,med);de=abs(cc-gm[None]).mean(2);good=vv&(de<25);sc=fac[jj]*3-de*.025;sc[~good]=-1e6;choose=sc.argmax(0);ok=good.sum(0)>=2;out=im.reshape(-1,3).copy();out[ix[ok]]=cc[choose[ok],cols[ok]]
 cv2.imwrite(str(O/f'east-bright-green-footprint-radiance{g}-private.png'),np.uint8(np.clip(out.reshape(H,W,3),0,255)));reports.append({'group':g,'rows':rs,'twoViewTexels':int(ok.sum()),'centerPosition':C[rs].mean(0).tolist()})
rep={'textureDimensions':[W,H],'perimeterMeters':float(per),'potentialFrontVisibleTexels':len(ix),'observedTexels':int(observed.sum()),'independentTwoViewTexels':int((count>=2).sum()),'boundedCompletionTexels':int(fill.sum()),'inferredUnseenTexels':int(unseen.sum()),'angularGroups':reports,'limits':'Actual native projected color on registered nonrectangular mapped upper footprint, self-occlusion checked, unseen physically plausible material. No whole-photo reserve used.'}
(O/'east-bright-green-footprint-texture-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='angularGroups'})
