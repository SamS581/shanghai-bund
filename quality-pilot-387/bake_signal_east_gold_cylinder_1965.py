"""Native photographic material on a physical cylindrical facade fitted from
independent training silhouette edges. Each texel belongs to a fixed curved
world surface; projection uses camera visibility and gold-colour corroboration.
Unseen back face remains an explicitly inferred material, not measured texture.
"""
import cv2,numpy as np,json
from scipy.ndimage import distance_transform_edt
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy
cv2.setNumThreads(4)
fit=json.load(open(O/'east-gold-cylinder-fit-public.json'));center=np.array(fit['worldCenterXZ']);R=fit['radiusMeters'];bottom,top=fit['estimatedVisibleFacadeHeightRange'];rows=[q['row'] for q in fit['observations']]
W,H=1280,768
x,y=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
theta=x.ravel()*2*np.pi;height=top-(top-bottom)*y.ravel()
P=np.c_[center[0]+R*np.cos(theta),height,center[1]+R*np.sin(theta)];N=np.c_[np.cos(theta),np.zeros(len(theta)),np.sin(theta)]
# Only surface normals visible from at least one training position are candidates.
directions=np.stack([C[i]-P for i in rows]);directions/=np.linalg.norm(directions,axis=2)[...,None];facing=np.einsum('ijk,jk->ij',directions,N);visible=(facing.max(0)>.12);ids=np.flatnonzero(visible);P=P[ids];fac=facing[:,ids]
def sample(im,x,y):
 a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;ok=(a>=0)&(a<im.shape[1]-1)&(b>=0)&(b<im.shape[0]-1)
 a=np.clip(a,0,im.shape[1]-2);b=np.clip(b,0,im.shape[0]-2)
 c=im[b,a]*(1-dx[:,None])*(1-dy[:,None])+im[b,a+1]*dx[:,None]*(1-dy[:,None])+im[b+1,a]*(1-dx[:,None])*dy[:,None]+im[b+1,a+1]*dx[:,None]*dy[:,None]
 return c,ok
colors=[];valid=[];stats=[]
for k,q in enumerate(fit['observations']):
 i=q['row'];im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));d=(P-C[i])@A.T;pix=d[:,:2]/d[:,2,None]*(2*F)+[2*cx-.5,2*cy-.5];col,ok=sample(im,pix[:,0],pix[:,1]);xx,yy=pix.T/2
 ok&=(fac[k]>.12)&(xx>q['left']-1.7)&(xx<q['right']+1.7)&(yy>=q['verticalTop']-3)&(yy<=q['verticalBottom']+3)
 hsv=cv2.cvtColor(np.uint8(np.clip(col,0,255)).reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3)
 # Warm curtainwall and dark horizontal bands; reject visible neighboring cool buildings/trees.
 warm=(hsv[:,0]>=8)&(hsv[:,0]<=36)&(hsv[:,1]>=25);dark=(hsv[:,2]<115)&(hsv[:,1]<100)
 ok&=warm|dark
 colors.append(col.astype(np.float32));valid.append(ok);stats.append({'row':i,'frontFacingVisibleTexels':int(ok.sum())})
c=np.stack(colors);v=np.stack(valid);med=np.nanmedian(np.where(v[:,:,None],c,np.nan),axis=0)
default=np.array([84.,181.,223.],np.float32);med=np.where(np.isfinite(med),med,default)
dev=np.abs(c-med[None]).mean(2);agree=v&(dev<35);count=agree.sum(0)
# Choose real native sample with best calibrated facing among corroborated colors. No averaging/blurring.
scores=fac*2.8-dev*.024;scores[~agree]=-1e6;best=np.argmax(scores,axis=0);cols=np.arange(len(ids));sel=c[best,cols];sel[count==0]=med[count==0]
img=np.tile(default,(H*W,1));img[ids]=sel;img=img.reshape(H,W,3)
observed=np.zeros(H*W,bool);observed[ids]=count>0;observed=observed.reshape(H,W)
# Bounded completion only around genuinely photographed facade; unseen remainder
# gets a neutral inferred gold material with modest horizontal window-band modulation.
dist,ix=distance_transform_edt(~observed,return_indices=True);fill=(~observed)&(dist<=35)
img[fill]=img[ix[0][fill],ix[1][fill]]
base=(~observed)&~fill;band=.86+.14*np.cos(2*np.pi*height.reshape(H,W)[base]/3.5)**3
img[base]=default*band[:,None]
cv2.imwrite(str(O/'east-gold-cylinder-consensus-private.png'),np.uint8(np.clip(img,0,255)))
# Build per-angle source material variants on same cylinder for physically observed reflections.
groups=[[44,47,50,53],[56,59,62,65],[68,71,74],[77,80,83,86,88]]
results=[]
for g,rs in enumerate(groups):
 jj=np.array([rows.index(i) for i in rs]);cc=c[jj];vv=v[jj];gm=np.nanmedian(np.where(vv[:,:,None],cc,np.nan),axis=0);gm=np.where(np.isfinite(gm),gm,med);de=np.abs(cc-gm[None]).mean(2);good=vv&(de<28);sc=fac[jj]*3-de*.025;sc[~good]=-1e6
 cho=np.argmax(sc,axis=0);cnt=good.sum(0);im=img.reshape(-1,3).copy();ok=cnt>=2;im[ids[ok]]=cc[cho[ok],cols[ok]]
 cv2.imwrite(str(O/f'east-gold-cylinder-radiance{g}-private.png'),np.uint8(np.clip(im.reshape(H,W,3),0,255)))
 results.append({'group':g,'rows':rs,'twoViewTexels':int(ok.sum()),'centerPosition':C[rs].mean(0).tolist()})
rep={'textureDimensions':[W,H],'frontVisiblePotentialTexels':len(ids),'observedTexels':int(observed.sum()),'independentTwoViewTexels':int((count>=2).sum()),'boundedCompletionTexels':int(fill.sum()),'inferredUnseenTexels':int(base.sum()),'sourceVisibility':stats,'angularGroups':results,'limits':'Visible curved facade atlas from actual source photometry, fixed cylinder; unseen back is physically plausible inferred gold band material, no reserve images used. Group radiance varies only material appearance, not geometry.'}
(O/'east-gold-cylinder-texture-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k not in ['sourceVisibility','angularGroups','limits']})
