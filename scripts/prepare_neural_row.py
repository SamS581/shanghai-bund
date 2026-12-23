"""Pack DA3 multiview depth from real central Bund photos into 3D textured meshes.
Inputs: model prediction NPZ from scripts/infer_neural_row.py, geo edges JSON.
Outputs are neural geometry estimates, not a survey.
"""
import numpy as np,json,sys,base64,hashlib,cv2
from pathlib import Path
from PIL import Image,ImageOps
from scipy.ndimage import map_coordinates
j=np.load(sys.argv[1]);D=j['depth'][0];C=j['depth_conf'][0];E=j['extrinsics'][0];K=j['intrinsics'][0];boxes=j['boxes'];paths=j['paths']
edges=json.load(open(sys.argv[2]))
items=[('1196704496',(667,1000),[(90,201),(517,155),(601,930),(48,937)],24),('1196704497',(667,1000),[(190,248),(494,160),(557,978),(108,988)],33.5),('1196704498',(1000,667),[(216,96),(831,174),(861,649),(191,650)],22.2),('177998982',(667,1000),[(126,348),(496,296),(559,950),(74,946)],28)]
A=[];B=[];ids=[];confidence=[]
for i,(id,size,quad,height) in enumerate(items,1):
 mat=cv2.getPerspectiveTransform(np.float32([(0,0),(1,0),(1,1),(0,1)]),np.float32(quad))
 edge=edges[id];a=np.array(edge['south']);b=np.array(edge['north'])
 for u in [.18,.5,.82]:
  for v in [.18,.45,.72]:
   pt=mat@np.array([u,v,1]);px=pt[:2]/pt[2]
   x0,y0,w,h,*_=boxes[i];x=x0+px[0]/size[0]*w;y=y0+px[1]/size[1]*h
   dep=map_coordinates(D[i],[[y],[x]],order=1)[0];conf=map_coordinates(C[i],[[y],[x]],order=1)[0]
   cam=np.linalg.inv(K[i])@np.array([x,y,1])*dep
   world=(cam-E[i,:,3])@E[i,:,:3];xz=(1-u)*a+u*b;target=[xz[0],height*(1-v),xz[1]]
   A.append(world);B.append(target);ids.append(id);confidence.append(conf)
A=np.array(A);B=np.array(B);confidence=np.array(confidence);ids=np.array(ids)
def fit(a,b,w):
 w=w/sum(w);u=(a*w[:,None]).sum(0);v=(b*w[:,None]).sum(0);aa=a-u;bb=b-v
 U,S,Vt=np.linalg.svd((aa*w[:,None]).T@bb);Q=U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt
 s=np.sum(S*np.array([1,1,np.linalg.det(U@Vt)]))/np.sum(w*np.sum(aa*aa,1));t=v-s*u@Q
 return s,Q,t
# The fourth building (Palace Hotel) is a large misregistration from this model.
# Fit the other three, report Palace independently; omit its standalone mesh.
include=ids!='177998982';w=np.clip(confidence,1,8)*include
for _ in range(6):
 s,R,t=fit(A,B,w);err=np.linalg.norm(A@R*s+t-B,axis=1);w=np.clip(confidence,1,8)*include/np.maximum(1,err/3)
stats={'scale':float(s),'fit_rmse_m':float(np.sqrt(np.mean(err[include]**2))),'fit_median_m':float(np.median(err[include])),'heldout_palace_median_m':float(np.median(err[~include])),'anchor_count':int(include.sum()),'fit_counts':{id:float(np.median(err[ids==id])) for id in set(ids)}}
print(stats)
# Compact fixed-grid meshes: each vertex is three signed centimetre integers
# relative to datum. Invalid samples are sentinel; browser cuts jumps in depth.
datum=np.array([-80.,0.,-45.]);views=[];out=Path('public/neural');out.mkdir(exist_ok=True)
# Mask only the visible architecture in the real source frames, preventing
# unreliable sky/road/person depths from becoming floating geometry.
polygons=[
 ((1200,800),[(0,315),(243,179),(366,135),(493,117),(550,103),(570,65),(590,57),(611,71),(624,105),(678,138),(735,166),(764,315),(747,393),(814,402),(884,451),(910,735),(0,775)]),
 ((667,1000),[(90,201),(517,155),(536,306),(554,449),(601,930),(48,937),(62,511),(68,361)]),
 ((667,1000),[(190,248),(211,205),(235,190),(258,195),(274,218),(410,190),(413,140),(448,108),(487,117),(503,161),(510,249),(557,978),(108,988),(140,694),(155,447)]),
 ((1000,667),[(216,96),(369,108),(368,57),(532,55),(686,99),(684,144),(831,174),(861,649),(191,650)])
]
for i in range(4):
 H,W=D.shape[1:];stride=3;ys=np.arange(1,H,stride);xs=np.arange(1,W,stride);U,V=np.meshgrid(xs,ys)
 rays=np.stack((U,V,np.ones_like(U)),axis=-1)@np.linalg.inv(K[i]).T
 depth=D[i][V,U];conf=C[i][V,U];loc=rays*depth[:,:,None];pred=(loc-E[i,:,3])@E[i,:,:3];world=pred@R*s+t
 x0,y0,w,h,*_=boxes[i]
 inside=(U>=x0+2)&(U<x0+w-2)&(V>=y0+2)&(V<y0+h-2)
 size,poly=polygons[i];clip=np.zeros((H,W),np.uint8)
 cv2.fillPoly(clip,[np.round(np.array(poly)/np.array(size)*[w,h]+[x0,y0]).astype(np.int32)],255)
 inside&=clip[V,U]>0
 # Discard sky, padding and extrapolated far points. Geometry remains
 # unaltered except for this support filter and the shared similarity fit.
 valid=inside&(conf>1.16)&np.isfinite(depth)&(depth>.01)&(world[:,:,0]>-180)&(world[:,:,0]<15)&(world[:,:,1]>-4)&(world[:,:,1]<75)&(world[:,:,2]>-180)&(world[:,:,2]<100)
 if i>0:
  id=items[i-1][0];a=np.array(edges[id]['south']);b=np.array(edges[id]['north'])
  lo,hi=min(a[1],b[1])-10,max(a[1],b[1])+10
  valid&=(world[:,:,2]>=lo)&(world[:,:,2]<=hi)&(world[:,:,0]<-45)
 packed=np.full(world.shape,-32768,dtype='<i2');packed[valid]=np.rint((world[valid]-datum)*100).astype('<i2')
 fname=f'central-view-{i}.webp'
 # High-resolution source texture using exact normalized letterbox.
 p=Path(str(paths[i]));p=Path(sys.argv[3])/p.name if not p.exists() else p;im=ImageOps.exif_transpose(Image.open(p)).convert('RGB')
 target=1512;tx0,ty0,tw,th=[int(round(a*target/W)) for a in [x0,y0,w,h]]
 tile=im.resize((tw,th),Image.Resampling.LANCZOS);tex=Image.new('RGB',(target,target),(160,160,160));tex.paste(tile,(tx0,ty0));tex.save(out/fname,quality=88,method=6)
 center=(-E[i,:,:3].T@E[i,:,3])@R*s+t
 forward=np.array([0,0,1.])@E[i,:,:3]@R
 fov=float(np.degrees(2*np.arctan(h/(2*K[i,1,1]))))
 views.append({'texture':fname,'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'width':len(xs),'height':len(ys),'sample0':[int(xs[0]),int(ys[0])],'stride':stride,'sourceSize':[W,H],'camera':center.tolist(),'forward':forward.tolist(),'verticalFov':fov,'validVertices':int(valid.sum()),'positionsCM':base64.b64encode(packed.tobytes()).decode()})
 print(i,'valid',valid.sum(),'camera',center,'forward',forward)
meta={'source':'Suicasmo, four visible-view meshes from five CC0 2025 photos; Depth Anything 3 Small, Apache-2.0, neural inference','datum':datum.tolist(),'stats':stats,'views':views,'limitations':'Approximate similarity alignment fitted to three mapped frontages and estimated heights; no independent metric survey. Palace standalone depth discarded as large heldout mismatch. Single-depth image surfaces, occlusions unresolved.'}
Path('data/reconstruction/neural-central-row.json').write_text(json.dumps(meta,separators=(',',':'))+'\n')
