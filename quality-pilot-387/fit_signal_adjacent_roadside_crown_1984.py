"""Source-supported visual hull for the conspicuous missing roadside crown
near a previously inferred trunk. Six training panoramas, two independent
reserve silhouette comparisons. Retains source uncertainty and does not
claim individual branches measured."""
import numpy as np,cv2,json
from pathlib import Path
from scipy.ndimage import binary_closing,label,gaussian_filter
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=q['C'],q['frame'],q['K']
# Actual broad crown region around the roadside trunk position. Training
# masks intentionally permit some adjacent vegetation; 3D intersection
# and the bounded local trunk neighborhood prevent unrelated skyline.
marks={int(k):v for k,v in json.load(open(O/'adjacent-roadside-crown-marks-private.json'))['training'].items()}
# Use broad actual foliage pixels (including dark foliage and leaf gaps),
# mask building/sky holes by hue and luminance, close tiny occlusion gaps.
def mask(i,poly):
 im=cv2.cvtColor(cv2.imread(str(O/f'local-canopy-source{i}-private.jpg')),cv2.COLOR_BGR2RGB);im=cv2.resize(im,(450,300),interpolation=cv2.INTER_AREA);a=im.astype(float);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2];lum=a@np.array([.2126,.7152,.0722]);m=np.zeros((300,450),np.uint8);cv2.fillPoly(m,[np.int32(poly)],1)
 col=(g>r*.90)&(g>b*1.07)&(lum<130)&(lum>3)
 m0=np.uint8(col & (m>0));cl=cv2.morphologyEx(m0,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8));cl=cv2.dilate(cl,np.ones((3,3),np.uint8));return cl*m
masks={i:mask(i,p)for i,p in marks.items()}
# Adjacent crown bounded near x207,z575. Test a wide box rather than fit a
# symmetric ellipsoid; measured color masks decide supported shape.
xyz=[np.arange(198,215.01,.30),np.arange(-.5,15.01,.30),np.arange(565,585.01,.30)];shape=tuple(len(v)for v in xyz)
p=np.stack(np.meshgrid(*xyz,indexing='ij'),axis=-1).reshape(-1,3);count=np.zeros(len(p),np.uint8)
for i,m in masks.items():
 a=(p-C[i])@A.T;uv=np.rint((a[:,:2]/np.maximum(a[:,2,None],1e-5)*K[0,0]+K[:2,2])/4).astype(int);ok=(a[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<450)&(uv[:,1]>=0)&(uv[:,1]<300);u=uv[ok];count[ok]+=m[u[:,1],u[:,0]]
# Require nearly all available views; use largest connected supported volume.
occ=(count.reshape(shape)>=6);occ=binary_closing(occ,iterations=1);lab,n=label(occ);sizes=np.bincount(lab.ravel());sizes[0]=0
if sizes.max():occ=lab==sizes.argmax()
q=p[occ.ravel()];print('total',len(p),'supported',len(q),'volume',len(q)*.027,'bounds',np.min(q,0),np.max(q,0))
# Native masks and exact positions remain private.
np.savez_compressed(O/'adjacent-roadside-crown-hull-private.npz',points=q,xyz0=np.array([a[0]for a in xyz]),shape=shape,spacing=.30,counts=count.reshape(shape),occupied=occ)
# Two reserve whole-photo source views: manual broad cover boundaries only
# for scoring the generated silhouette, never for hull carving.
reserves={int(k):v for k,v in json.load(open(O/'adjacent-roadside-crown-marks-private.json'))['reserves'].items()}
rows=[]
for i,m in {**masks,**{i:mask(i,p)for i,p in reserves.items()}}.items():
 a=(q-C[i])@A.T;uv=np.rint((a[:,:2]/a[:,2,None]*K[0,0]+K[:2,2])/4).astype(int);ok=(a[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<450)&(uv[:,1]>=0)&(uv[:,1]<300);v=uv[ok]
 out=np.zeros((300,450),np.uint8);out[v[:,1],v[:,0]]=1;out=cv2.dilate(out,np.ones((5,5),np.uint8))
 im=cv2.resize(cv2.imread(str(O/f'local-canopy-source{i}-private.jpg')),(450,300));vis=im.copy();z=(out>0);vis[z]=(vis[z]*.55+np.array([40,190,230])*.45).astype(np.uint8);cv2.imwrite(str(O/f'adjacent-roadside-crown-overlay{i}-private.jpg'),vis)
 rows.append({'row':i,'reserve':i in reserves,'predictedPixels':int(z.sum()),'foregroundMaskPixels':int(m.sum()),'overlap':int(np.count_nonzero(z & (m>0))),'precision':float(np.count_nonzero(z & (m>0))/max(z.sum(),1)),'recall':float(np.count_nonzero(z & (m>0))/max(m.sum(),1))})
print(rows)
(O/'adjacent-roadside-crown-hull-public.json').write_text(json.dumps({'limits':'Bounded source-supported visual hull from six training masks; two whole-photo reserve silhouettes separately. No branch detail or measured leaf depth.','spacingM':.30,'supportedVoxelCount':len(q),'volumeM3':len(q)*.027,'extentM':np.ptp(q,axis=0).tolist(),'views':rows},indent=2));(O/'adjacent-roadside-crown-marks-private.json').write_text(json.dumps({'training':marks,'reserves':reserves}))
