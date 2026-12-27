"""Build a physical roof/podium hypothesis from training-only landmarks and bake corroborated face colors."""
from pathlib import Path
import numpy as np,json,warnings
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-south-historic-plan-1901';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-south-historic-roof-1898/historic-roof-fit-public.json'));P={n:np.array(q['XYZ'])for n,q in R['fits'].items()}
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};train=[60,63,65,67,71,73,75,77,79,81,83,86,88];assert all(cams[i]['role']=='training'for i in train)
ims={i:np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255 for i in train}
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def proj(i,X):
 C,f,r,u,q=frame(i);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z
# A single level eave is a physical constraint; fit the two full sets jointly, not reserve photos.
near=P['pyramidNearEave'];left=P['pyramidLeftEave'];obs=R['marks']
def eave_res(x):
 a=np.array([x[0],x[4],x[1]]);b=np.array([x[2],x[4],x[3]])
 return np.concatenate([proj(int(i),p)[0]-xy for k,p in [('pyramidNearEave',a),('pyramidLeftEave',b)]for i,xy in obs[k].items()])
fit=least_squares(eave_res,[near[0],near[2],left[0],left[2],(near[1]+left[1])/2],loss='soft_l1',f_scale=2.5);a=np.array([fit.x[0],fit.x[4],fit.x[1]]);b=np.array([fit.x[2],fit.x[4],fit.x[3]]);t=(b-a);t/=np.linalg.norm(t);n=np.array([-t[2],0,t[0]]);apex=P['pyramidApex'];depth=float(np.clip(2*((apex-a)@n),8,16));depth=max(depth,10.5)
# Extend the two observed corners along a physically plausible inferred roof depth. Back is not measured.
corners=np.stack([a,b,b+depth*n,a+depth*n]);eave=a[1];base=31.14
faces=[];materials=[]
def add(name,vertices,category,texture=True):
 p=np.asarray(vertices,float);faces.append({'name':name,'vertices':p.tolist(),'category':category,'texture':texture})
# Corners in front-left edge order, orient normals later toward exterior.
for k in range(4):
 j=(k+1)%4;u=corners[k].copy();v=corners[j].copy();U=u.copy();V=v.copy();U[1]=base;V[1]=base
 add(f'pyramid-wall-{k}',[U,V,v,u],'stone');add(f'pyramid-roof-{k}',[u,v,apex],'roof')
add('pyramid-base',[[u[0],base,u[2]]for u in corners],'stone',False)
# Approximate shallow elliptical glazing crown near the other end; size from three apparent silhouette widths.
centre=P['domeCrown'].copy();domeBase=base;drumTop=centre[1]-2.35;rA=6.1;rB=4.8;N=24
# Along t roughly parallel to front facade; radius in shore-normal direction is conservatively inferred.
def ring(y,rad):
 return np.array([np.array([centre[0],y,centre[2]])+rad*(rA*np.cos(q)*t+rB*np.sin(q)*n)for q in np.linspace(0,2*np.pi,N,endpoint=False)])
low=ring(domeBase,1);high=ring(drumTop,1)
for k in range(N):
 j=(k+1)%N;add(f'dome-drum-{k}',[low[k],low[j],high[j],high[k]],'stone')
# Smooth shallow cap with actual 3D ribs rather than a billboard. Ellipse inferred from silhouette.
last=high
for step in range(1,5):
 q=step*np.pi/10;y=drumTop+(centre[1]-drumTop)*np.sin(q);now=ring(y,np.cos(q))
 for k in range(N):
  j=(k+1)%N;add(f'dome-roof-{step}-{k}',[last[k],last[j],now[j],now[k]],'roof',False)
 last=now
for k in range(N):add(f'dome-cap-{k}',[last[k],last[(k+1)%N],centre],'roof',False)
# Bake per-plane material color only where training cameras agree. Do not place textures on unobserved rear surfaces.
# Projected source pixels are low-angle illumination samples, not material measurements.
for face in faces:
 p=np.array(face['vertices']);cat=face['category'];name=face['name']
 if not face['texture']:continue
 if len(p)==3:W,H=128,80
 elif name.startswith('dome'):W,H=28,48
 else:W,H=160,92
 U,V=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
 if len(p)==3:
  X=p[0]+U[...,None]*(p[1]-p[0])+V[...,None]*(p[2]-p[0]);shape=U+V<=1
 else:
  X=(1-V[...,None])*(p[0]+U[...,None]*(p[1]-p[0]))+V[...,None]*(p[3]+U[...,None]*(p[2]-p[3]));shape=np.ones((H,W),bool)
 normal=np.cross(p[1]-p[0],p[2]-p[0]);normal/=np.linalg.norm(normal);mid=p.mean(0)
 if cat=='roof':
  if normal[1]<0:normal=-normal
 else:
  cen=centre if name.startswith('dome')else corners.mean(0)
  if normal@(mid-cen)<0:normal=-normal
 raw=[];valid=[]
 for i in train:
  im=ims[i];XY,z=proj(i,X);xx,yy=XY.transpose(2,0,1);col=np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='nearest')for k in range(3)],-1);C=np.array(cams[i]['C']);d=C-X;cos=(d@normal)/np.linalg.norm(d,axis=2);lum=col.mean(2);sat=col.max(2)-col.min(2)
  # Colors consistent with stone/glass/roof, not tree canopy, bright sky or bright lamps.
  ok=shape&(z>80)&(cos>.15)&(xx>=2)&(xx<im.shape[1]-2)&(yy>30)&(yy<im.shape[0]-2)&(lum>.115)&(lum<.80)&(sat<.38)&~((col[...,1]>col[...,0]*1.12)&(col[...,1]>col[...,2]*1.1))&~((col[...,2]>col[...,0]*1.18)&(col[...,2]>.6))&~((col[...,0]>.8)&(col[...,1]>.65)&(col[...,2]<.35))
  raw.append(col);valid.append(ok)
 raw=np.array(raw);valid=np.array(valid)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
 med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.105);support=shape&(agree.sum(0)>=3)
 if support.sum()<max(28,shape.sum()*.12):face['support']=int(support.sum());continue
 alpha=gaussian_filter(binary_erosion(support,iterations=1).astype(float),.65)*.95;color=np.clip(med*1.10,0,1)
 Image.fromarray(np.uint8(np.round(np.concatenate([color,alpha[...,None]],2)*255)),'RGBA').transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(O/(name+'-private.png'))
 face.update({'atlas':name+'-private.png','support':int(support.sum()),'shapeTexels':int(shape.sum()),'medianRGB':np.median(med[support],axis=0).tolist()})
 print(name,int(support.sum()),int(shape.sum()),flush=True)
rec={'limits':'Observed pyramid apex and two corners, shared training-fitted eave level. Inferred rear depth, hidden walls and shallow dome shape, dome width from approximate visible training silhouettes. Texture samples from >=3 agreeing training views, no reserve color; possible same-surface ambiguity remains. No claim surveyed geometry.','trainingRows':train,'pyramid':{'cornersXYZ':corners.tolist(),'apexXYZ':apex.tolist(),'eaveY':float(eave),'baseY':base,'inferredDepthM':depth,'trainingEaveResidualPx':np.linalg.norm(eave_res(fit.x).reshape(-1,2),axis=1).tolist()},'dome':{'centreXYZ':centre.tolist(),'baseY':base,'drumTopY':float(drumTop),'radiusM':[rA,rB]},'faces':faces,'trainingSupportedTexels':sum(q.get('support',0)for q in faces if 'atlas'in q)}
(O/'historic-plan-public.json').write_text(json.dumps(rec,indent=2));print('support',rec['trainingSupportedTexels'],'faces',len(faces))
