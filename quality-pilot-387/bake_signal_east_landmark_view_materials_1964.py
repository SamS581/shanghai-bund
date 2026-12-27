"""Bake registered native radiance atlases on the same fitted landmark planes.
Every texel maps to one fixed world position; source selection uses only
training-image agreement/depth visibility. Grouped atlases model observed
view-dependent facade reflection colours, not view-dependent geometry.
"""
import cv2,numpy as np,json
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,W,H,skyline_mask,load
cv2.setNumThreads(5)
D=np.load(O/'east-direct-landmark53-private.npz');rep=json.load(open(O/'east-direct-landmark-planes-public.json'));selected=[x for x in rep['landmarks'] if x['selectedForTrial']]
Nw,Nh=2*W,2*H;label=np.zeros((H,W),np.uint8);poses=[];off=0
for k,q in enumerate(selected,1):
 n=q['vertices'];p=D['position'][off:off+n];uv=D['uv'][off:off+n];x=np.rint(uv[:,0]*W-.5).astype(int);y=np.rint((1-uv[:,1])*H-.5).astype(int);label[y,x]=k
 X=(p-C[53])@A.T;B=np.c_[X[:,:2],np.ones(len(p))];plane=np.linalg.lstsq(B,X[:,2],rcond=None)[0];poses.append(plane);off+=n
assert off==len(D['position'])
labels=cv2.resize(label,(Nw,Nh),interpolation=cv2.INTER_NEAREST);Y,X=np.nonzero(labels);idx=labels[Y,X]-1;planes=np.array(poses)[idx];rx=(X+.5-2*cx)/(2*F);ry=(Y+.5-2*cy)/(2*F);z=planes[:,2]/(1-planes[:,0]*rx-planes[:,1]*ry);P=np.c_[rx*z,ry*z,z]@A+C[53]
groups=[[44,47,50,53],[56,59,62,65],[68,71,74],[77,80,83,86,88]];rows=sum(groups,[])
colors=[];valid=[];stats=[]
def sample(im,x,y):
 # bilinear image sampler in chunks to avoid OpenCV remap's 32767 dimension cap.
 a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;ok=(a>=0)&(a<im.shape[1]-1)&(b>=0)&(b<im.shape[0]-1)
 a=np.clip(a,0,im.shape[1]-2);b=np.clip(b,0,im.shape[0]-2)
 c=im[b,a]*(1-dx[:,None])*(1-dy[:,None])+im[b,a+1]*dx[:,None]*(1-dy[:,None])+im[b+1,a]*(1-dx[:,None])*dy[:,None]+im[b+1,a+1]*dx[:,None]*dy[:,None]
 return c,ok
for i in rows:
 im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));q=(P-C[i])@A.T;zz=q[:,2];xy=q[:,:2]/zz[:,None]*(2*F)+[2*cx-.5,2*cy-.5]
 c,ok=sample(im,xy[:,0],xy[:,1]);xx=np.clip(np.rint(xy[:,0]/2).astype(int),0,W-1);yy=np.clip(np.rint(xy[:,1]/2).astype(int),0,H-1)
 src,_=load(i);mask=skyline_mask(src);ok&=mask[yy,xx]&(zz>300)&(zz<2200)
 depthpath=O/f'dense-ref{i}-private.npz'
 if depthpath.exists():
  d=np.load(depthpath)['depth'];local=d[yy,xx];ok&=~((local>0)&(local<zz-np.maximum(30,zz*.05)))
 colors.append(c.astype(np.float32));valid.append(ok);stats.append({'trainingRow':i,'nonSkyDepthVisibleTexels':int(ok.sum())})
c=np.stack(colors);v=np.stack(valid);arr=np.where(v[:,:,None],c,np.nan)
med=np.nanmedian(arr,axis=0);base=c[rows.index(53)];med=np.where(np.isfinite(med),med,base)
dev=np.nanmean(abs(c-med[None]),axis=2);good=v&(dev<29)
# Native primary colour retained when supported, otherwise choose a consistent observation.
mask=np.zeros((Nh,Nw),np.uint8);mask[Y,X]=255
globalScore=dev+np.abs(np.array(rows)[:,None]-53)*.09;globalScore[~good]=1e6
choice=np.argmin(globalScore,axis=0);native=rows.index(53);choice=np.where(good[native],native,choice)
cols=np.arange(len(X));glob=c[choice,cols];glob[np.sum(good,axis=0)<2]=base[np.sum(good,axis=0)<2]
def save(name,colors):
 im=np.zeros((Nh,Nw,3),np.uint8);im[Y,X]=np.uint8(np.clip(colors,0,255))
 # Extend source-colour edges two native pixels, preventing black filtering at actual silhouette.
 from scipy.ndimage import distance_transform_edt
 dist,ix=distance_transform_edt(mask==0,return_indices=True);fill=(mask==0)&(dist<=3)
 im[fill]=im[ix[0][fill],ix[1][fill]];cv2.imwrite(str(O/name),im)
save('east-direct-landmark-consensus-private.png',glob)
reports=[]
for k,group in enumerate(groups):
 ids=np.array([rows.index(i) for i in group]);cc=c[ids];vv=v[ids];m=np.nanmedian(np.where(vv[:,:,None],cc,np.nan),axis=0)
 m=np.where(np.isfinite(m),m,med);dd=np.abs(cc-m[None]).mean(2);g=vv&(dd<24)
 # Pick one actual colour sample closest to group median, favouring central viewpoint;
 # avoid averaging fine facade windows. Unsupported texels use global consensus.
 center=np.mean(group);score=dd*.8+np.abs(np.array(group)[:,None]-center)*.28;score[~g]=1e6
 best=np.argmin(score,axis=0);ok=g.sum(0)>=2;out=glob.copy();out[ok]=cc[best[ok],cols[ok]]
 save(f'east-direct-landmark-radiance-group{k}-private.png',out)
 reports.append({'group':k,'rows':group,'twoViewSupportedTexels':int(ok.sum()),'supportedFraction':float(ok.mean()),'centerPosition':C[group].mean(0).tolist()})
(O/'east-direct-landmark-radiance-public.json').write_text(json.dumps({'fixedTexels':len(X),'globalTwoViewSupportedTexels':int((good.sum(0)>=2).sum()),'primarySupportedTexels':int(good[native].sum()),'sourceVisibility':stats,'groups':reports,'limits':'Fixed geometry and UV; native training photo colour observations only. Chooses medoid-like actual texel rather than averaging windows. Angular groups may capture lighting/reflection differences; independent actual views pending.'},indent=2))
print('fixed texels',len(X),'global support',int((good.sum(0)>=2).sum()),'groups',[(q['group'],round(q['supportedFraction'],3))for q in reports])
