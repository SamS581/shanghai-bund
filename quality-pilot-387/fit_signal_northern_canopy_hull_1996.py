"""Source-only bounded visual hull of actual crown silhouettes. Distinguish
existing inferred foliage from novel corroborated volume; no measured
leaf depth claim. Six training photos, two reserved silhouettes."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.ndimage import label,binary_closing
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=q['C'],q['A'],q['K'];T=np.load(R/'northern-inferred-tree-geometry-private.npz');M=json.loads((R/'northern-canopy-training-contours-private.json').read_text());crop=np.array(M['previewCropXYXY']);size=np.array(M['previewSize']);rng=np.random.default_rng(1996)
P=[];grounds=[]
for n in T.files:
 p=T[n]
 if n.endswith('_leaves'):P.append(p[rng.choice(len(p),min(20000,len(p)),replace=False)])
 elif n.endswith('_branches'):grounds.append(p[p[:,1]<p[:,1].min()+.4].mean(0))
P=np.concatenate(P);G=np.array(grounds);base=np.mean(C[49:57],axis=0);base[1]=0
F=C[56]-C[49];F[1]=0;F/=np.linalg.norm(F);N=np.cross(np.array([0.,1.,0.]),F);N/=np.linalg.norm(N)
if np.median((G-base)@N)<0:N*=-1
gT=(G-base)@F;gN=(G-base)@N
spacing=.40;coords=[np.arange(min(gT.min(),((C[49]-base)@F))-12,max(gT.max(),((C[56]-base)@F))+20,spacing),np.arange(4.5,min(30,max(23,gN.max()+8)),spacing),np.arange(-3,8,spacing)]
t,n,h=np.meshgrid(*coords,indexing='ij');p=base+t[...,None]*F+n[...,None]*N+h[...,None]*np.array([0,1,0]);shape=t.shape;p=p.reshape(-1,3)
def color(im):
 a=im.astype(np.float32)/255;r,g,b=a.transpose(2,0,1);l=a@np.array([.2126,.7152,.0722]);return (g>r*.86)&(g>b*1.075)&(l<.40)&(l>.014),l
def project(v,i):
 a=(v-C[i])@A.T;uv=a[:,:2]/np.maximum(a[:,2,None],1e-6)*K[0,0]+K[:2,2];return uv,a[:,2]
support=np.zeros(len(p),np.uint8);conflict=np.zeros(len(p),np.uint8);visible=np.zeros(len(p),np.uint8);masks={}
for i in map(int,q['rows']):
 im=cv2.imread(str(R/f'northern-canopy-training{i}-private.jpg'))[...,::-1];m0,l=color(im);mark=np.array(M['contours'][str(i)])*((crop[2:]-crop[:2])/size)+crop[:2];xg=np.arange(im.shape[1]);top=np.interp(xg,mark[:,0],mark[:,1]);yg=np.arange(im.shape[0])[:,None]
 zone=(xg[None,:]>=mark[0,0])&(xg[None,:]<=mark[-1,0])&(yg>=top[None,:]-10)&(yg<top[None,:]+180)
 m=cv2.morphologyEx((m0&zone).astype('uint8'),cv2.MORPH_CLOSE,np.ones((11,11),np.uint8));m=cv2.dilate(m,np.ones((5,5),np.uint8));m&=zone.astype('uint8');masks[i]=m
 uv,depth=project(p,i);x,y=uv.T;cx=np.clip(np.rint(x).astype(int),0,im.shape[1]-1);cy=np.clip(np.rint(y).astype(int),0,im.shape[0]-1);valid=(depth>1)&(x>=mark[0,0])&(x<=mark[-1,0])&(y>=0)&(y<im.shape[0]);support+=valid&(m[cy,cx]>0);visible+=valid;conflict+=valid&(y<np.interp(x,mark[:,0],mark[:,1])-12)&(l[cy,cx]>.23)
occ=((support>=4)&(conflict<=1)&(support>=visible*.66)).reshape(shape)
lab,nlab=label(occ);ss=np.bincount(lab.ravel());ss[0]=0;keep=np.flatnonzero(ss>=30);keep=keep[keep>0];occ=np.isin(lab,keep);pts=p[occ.ravel()]
dist,_=cKDTree(P).query(pts,k=1);novel=pts[dist>1.2]
# Keep support components before creating any physical foliage; connected
# regions with existing tree overlap may need geometry adjustment, not fill.
print('grid',len(p),'support',len(pts),'components',len(keep),'novel',len(novel))
np.savez_compressed(R/'northern-canopy-hull-private.npz',points=pts,novel=novel,spacing=spacing,F=F,N=N,base=base,coords0=[a[0]for a in coords],shape=shape,occupied=occ,labels=lab)
rep={'limits':'Training visual-hull corroboration only; no stereo depth, no surveyed tree locations or automatic geometry placement. Existing geometric sample nearest-distance is a diagnostic.','voxelSizeM':spacing,'testedVoxels':len(p),'trainingSupportedVoxels':len(pts),'componentCount':len(keep),'novelVoxelsBeyond1p2M':len(novel),'componentVolumesM3':sorted((ss[keep]*spacing**3).tolist(),reverse=True)}
# Reserve source foliage mask only for qualitative silhouette prediction.
for i,j in [(53,0),(52,2)]:
 im=cv2.imread(str(R/f'nearby-night-neighbor-dusk-original-compass-ultrawide-{j}-private.jpg'))[...,::-1]
 # source0 frame matches fixed training; source2 direction differs. Use only
 # row53 exact matching frame here; row52 evaluated by full rendered test.
 if i!=53:continue
 uv,dep=project(pts,i);x,y=np.rint(uv).astype(int).T;ok=(dep>0)&(x>=0)&(x<im.shape[1])&(y>=0)&(y<im.shape[0]);mask=np.zeros(im.shape[:2],np.uint8);mask[y[ok],x[ok]]=1;mask=cv2.dilate(mask,np.ones((7,7),np.uint8));out=im.copy();out[mask>0]=(out[mask>0]*.65+np.array([35,225,195])*.35).astype(np.uint8);cv2.imwrite(str(R/'northern-canopy-hull-reserve53-private.jpg'),out[...,::-1])
(R/'northern-canopy-hull-public.json').write_text(json.dumps(rep,indent=2));print(rep)
