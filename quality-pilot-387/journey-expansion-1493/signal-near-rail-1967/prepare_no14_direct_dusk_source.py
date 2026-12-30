"""Real native-geometry direct dusk source texture with exact retained world mapping.
No moving content; depth self-occlusion and static semantic gates, >=3 train color
agreement. Frozen before held source. Existing inferred atlas and day/night untouched."""
import io,json,zipfile,warnings,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,minimum_filter,binary_fill_holes,distance_transform_edt
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((P/'west-no14-native-detailed-facade-uv-private.json').open());J=json.load((P/'west-no14-indexed-shader-private.json').open())
# Exact old world mapping. All four connected materials must match the prior atlas mapping.
def mapping(m):
 n={n['name']:n for n in m['nodes']};get=lambda k,i:n[k]['inputs'][i]['value']
 assert [n[x]['operation']for x in ['Vector Math','Vector Math.001','Math','Math.001','Math.002','Math.003']]==['SUBTRACT','DOT_PRODUCT','SUBTRACT','DIVIDE','SUBTRACT','DIVIDE']
 return (get('Vector Math',1),get('Vector Math.001',1),get('Math',1),get('Math.001',1),get('Math.002',1),get('Math.003',1))
maps=[mapping(m)for m in J.values()];assert all(x==maps[0]for x in maps)
origin,t,u0,us,z0,zs=maps[0];origin=np.array(origin);t=np.array(t);N=np.array([t[1],-t[0],0]);assert N[0]>.9
eligible={'700 actual front stone':1,'700 physical trim actual front':2,'700 actual front glazing':3,'700 actual entrance polished stone':4}
tri=[]
for o in D['objects']:
 V=np.array(o['vertices'])
 for f,idx in zip(o['faces'],o['faceMaterial']):
  mat=o['materials'][idx]if idx<len(o['materials']) else None
  # Roof polygons triangulated as conservative fans for self-occlusion only.
  for i in range(1,len(f)-1):tri.append((V[[f[0],f[i],f[i+1]]],eligible.get(mat,0)))
def raster(T,H,W,near='max',attrs=0):
 depth=np.full((H,W),-np.inf if near=='max'else np.inf,np.float32);data=np.zeros((H,W,attrs),np.float32)if attrs else None;group=np.zeros((H,W),np.uint8)
 for ps,z,v,g in T:
  if not np.isfinite(ps).all()or not np.isfinite(z).all():continue
  a,b,c=ps;det=np.cross(b-a,c-a)
  if abs(det)<1e-8:continue
  x0=max(0,int(np.floor(ps[:,0].min())));x1=min(W-1,int(np.ceil(ps[:,0].max())));y0=max(0,int(np.floor(ps[:,1].min())));y1=min(H-1,int(np.ceil(ps[:,1].max())))
  if x1<x0 or y1<y0:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);p=np.stack([xx-a[0],yy-a[1]],-1);s=(p[...,0]*(c-a)[1]-p[...,1]*(c-a)[0])/det;r=((b-a)[0]*p[...,1]-(b-a)[1]*p[...,0])/det
  ok=(s>=-1e-5)&(r>=-1e-5)&(s+r<=1.00001);w0=1-s-r
  zz=w0*z[0]+s*z[1]+r*z[2];cur=depth[y0:y1+1,x0:x1+1];mask=ok&(zz>cur if near=='max'else zz<cur)
  if not mask.any():continue
  cur[mask]=zz[mask];group[y0:y1+1,x0:x1+1][mask]=g
  if attrs:
   values=w0[...,None]*v[0]+s[...,None]*v[1]+r[...,None]*v[2];data[y0:y1+1,x0:x1+1][mask]=values[mask]
 return depth,data,group
W,H=480,670
T=[]
for v,g in tri:
 u=(v-origin)@t;ps=np.c_[(u-u0)/us*W,(1-(v[:,2]-z0)/zs)*H];z=(v-origin)@N;T.append((ps,z,v,g))
_,world,group=raster(T,H,W,'max',3);valid=(group>0)
# Erode physical mask near geometry and material transitions to avoid source silhouette contamination.
safe=minimum_filter(valid.astype(np.uint8),size=3)>0
# Training-preview silhouette leaked pale sky at native roof edges because
# the independently measured native landmark offsets are ~0.8–1.75m.
# Conservative physical erosion of the *exterior* outline only (fill interior
# window holes), 0.9m. No held color/mesh fitting.
outer=binary_fill_holes(valid);distance=distance_transform_edt(np.pad(outer,1),sampling=(zs/H,us/W))[1:-1,1:-1]
safe &= distance>.9
Y,X=np.where(safe);points=world[Y,X].astype(float);groups=group[Y,X]
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
def sample(role):
 colors=[];gates=[];rows=[]
 for c in json.load((P/f'west-no14-heritage-{role}-cameras-private.json').open()):
  row=c['row'];p=poses[row];assert role==p['role']==c['role'];rows.append(row);O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame']);F=c['focal'];pr=np.array(c['principal']);w,h=c['size'];img=np.asarray(Image.open(P/f'west-no14-heritage-{row}-{role}-private.jpg').convert('RGB'),np.float32)/255
  # Perspective depth raster over every native building surface. Interpolating
  # inverse camera-depth is perspective-correct for the source visibility gate.
  dtri=[]
  for v,g in tri:
   a=(v-O)@A.T
   if (a[:,2]<=1).any():continue
   ps=pr+F*a[:,:2]/a[:,2:];dtri.append((ps,1/a[:,2],None,g))
  dep,_,_=raster(dtri,h,w,'max',0)
  v=(points-O)@A.T;pix=pr+F*v[:,:2]/v[:,2:];ix=np.clip(np.floor(pix[:,0]).astype(int),0,w-1);iy=np.clip(np.floor(pix[:,1]).astype(int),0,h-1)
  zz=dep[iy,ix];nativeZ=np.divide(1,zz,out=np.full_like(zz,np.inf),where=zz>0);depthok=abs(nativeZ-v[:,2])<.35
  col=np.stack([map_coordinates(img[...,k],[pix[:,1]-.5,pix[:,0]-.5],order=1,mode='constant',cval=0)for k in range(3)],-1)
  # Building semantic class only, source eroded in full panorama. Exclude people,
  # vehicles, trees and sky; no moving-source appearance intentionally baked.
  sem=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))));semok=minimum_filter((sem==2).astype(np.uint8),size=3)>0
  rr=(points@B-np.asarray(p['cameraLocalM']));rr/=np.linalg.norm(rr,axis=1)[:,None];l=rr@np.asarray(p['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));lh,lw=sem.shape;sy=np.clip(((.5-e/np.pi)*lh).astype(int),0,lh-1);sx=(((theta/(2*np.pi)+.5)%1)*lw).astype(int)
  gate=depthok&semok[sy,sx]&~((col.mean(1)>.75)&((col[:,0]-col[:,2])>.12)&(points[:,2]>15))&(v[:,2]>1)&(pix[:,0]>2)&(pix[:,0]<w-3)&(pix[:,1]>2)&(pix[:,1]<h-3)
  colors.append(col);gates.append(gate);print(role,row,'visible clean texels',int(gate.sum()),flush=True)
 return np.array(colors),np.array(gates),rows
col,gate,rows=sample('train')
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(gate[...,None],col,np.nan),axis=0);dev=np.mean(abs(col-med),axis=-1);agree=gate&(dev<.075)
 # Exclude unstable moving illumination / reflection; for every selected texel
 # at least three corroborating views and >=70% of clean visibility.
 keep=(agree.sum(0)>=3)&(agree.sum(0)>=.7*gate.sum(0))
 direct=np.nanmedian(np.where(agree[...,None],col,np.nan),axis=0)
img=np.zeros((H,W,4),np.uint8);img[Y[keep],X[keep],:3]=np.uint8(np.clip(direct[keep]*255,0,255));img[Y[keep],X[keep],3]=255
Image.fromarray(img,'RGBA').save(P/'no14-direct-observed-dusk-candidate-private.png')
report=dict(resolution=[W,H],nativeFrontPixels=int(valid.sum()),exteriorSilhouetteErosionM=.9,safeNativeInteriorPixels=int(safe.sum()),strictObservedTexels=int(keep.sum()),coverage=float(keep.sum()/max(1,valid.sum())),byMaterial={str(k):int(((groups==k)&keep).sum())for k in eligible.values()},trainingRows=rows,gate={'minimumTrainViews':3,'agreementFraction':.7,'maxSourceMeanRGBDeviation':.075,'minimumComparedHeldViews':3,'minHeldOverlapTexelsPerView':1000,'maxPerViewRelativeMAE':1.03,'maxPooledRelativeMAE':.90},limits='Actual source projected onto exact retained physical geometry, native full facade depth self-occlusion and eroded building source semantic. Camera appearance only, not physical albedo/light. No actual render or day/night modification.')
(P/'no14-direct-dusk-training-frozen-private.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(P/'no14-direct-dusk-native-world-private.npz',Y=Y,X=X,points=points,groups=groups,keep=keep)
print(report,flush=True)
