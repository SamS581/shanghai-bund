"""Project calibrated real alternate-light training photos onto the already
verified viewer-local dusk depth proxy. CPU preparation only. Masks exclude
non-city subjects. Unobserved regions remain transparent.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,math
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387');out=p/'alternate-proxy-548';out.mkdir(exist_ok=True)
r=p/'skyline-route-525';sources=json.load(open(r/'manifest-private.json'))['sources'];route=np.array(json.load(open('release382/Full-scene/scene-manifest.json'))['splat']['routePointsM']);route=route[np.argsort(route[:,2])];env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
W,H=1024,512;f=W/(2*math.tan(math.radians(95)/2));cy=.77*H;V,U=np.mgrid[:H,:W]
def bilinear(g,u,v):
 x=np.clip(u,0,g.shape[1]-1.00001);y=np.clip(v,0,g.shape[0]-1.00001);i=x.astype('i4');j=y.astype('i4');dx=x-i;dy=y-j
 if g.ndim==3:dx=dx[...,None];dy=dy[...,None]
 return (1-dy)*((1-dx)*g[j,i]+dx*g[j,i+1])+dy*((1-dx)*g[j+1,i]+dx*g[j+1,i+1])
def geometry(z):
 C=np.array([np.interp(z,env[:,0],env[:,1]),0.,z]); 
 # Ground plane in measured common scene coordinates, exact same walking height.
 m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];a,b,c=m['planeYXZ'];y=a*C[0]+b*z+c
 for q in m['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*C[0]+b*z+c)*t
 C[1]=y+1.65;near=sorted(sources,key=lambda q:abs(q['C'][2]-z))[:4];ds=np.array([abs(q['C'][2]-z) for q in near]);weights=1/(ds+1.5)**1.75;weights/=weights.sum()
 data=[np.load(r/(q['sourceId']+'-depth-private.npz')) for q in near];grids=[a['worldXQuarterM'].astype('f4')/4 for a in data];x=grids[0].copy();supports=np.zeros(x.shape,'u1')
 for _ in range(4):
  d=x-C[0];py=C[1]+(cy-V-.5)/f*d;pz=C[2]+(U+.5-W/2)/f*d;vals=[];ww=[];supports.fill(0)
  for q,g,w,a in zip(near,grids,weights,data):
   D=np.maximum(x-q['C'][0],60);u=f*(pz-q['C'][2])/D+W/2-.5;v=cy-f*(py-q['C'][1])/D-.5;ok=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)
   vals.append(bilinear(g,u,v));ww.append(ok*w);supports+=np.uint8(ok&(bilinear(a['support'].astype('f4'),u,v)>.1))
  vals=np.stack(vals);ww=np.stack(ww);med=np.median(vals,axis=0);ww/=1+(abs(vals-med)/85)**2;sumw=ww.sum(0);x=np.where(sumw>1e-8,.55*x+.45*(vals*ww).sum(0)/np.maximum(sumw,1e-8),x)
 d=x-C[0];P=np.stack([x,C[1]+(cy-V-.5)/f*d,C[2]+(U+.5-W/2)/f*d],-1)
 # Project actual lamp-free dusk city masks into the same geometry. This
 # silhouette is independently observed by the local camera network.
 masks=[]
 for q in near:
  sc=np.array(q['C']);dd=np.maximum(P[...,0]-sc[0],60);uu=f*(P[...,2]-sc[2])/dd+W/2-.5;vv=cy-f*(P[...,1]-sc[1])/dd-.5
  mask=np.array(Image.open(r/(q['sourceId']+'-city.webp')).convert('RGBA'))[:,:,3].astype('f4')/255
  ok=(uu>=0)&(uu<W-1)&(vv>=0)&(vv<H-1)
  masks.append(bilinear(mask,uu*2+.5,vv*2+.5)*ok)
 gate=(np.stack(masks)>.35).sum(0)>=2
 return C,P,supports,gate
results=[]
for mode,root in [('day',Path('private-day-wide-306')),('night',Path('private-night-train'))]:
 manifest=json.load(open(root/'manifest.json'));views=[q for q in manifest['views'] if q.get('role')=='train' and 'cameraWorldM' in q];assets=[]
 for i,q in enumerate(views):
  img=root/'train/images'/q['name']
  if not img.is_file():continue
  mask=root/'train/masks'/(q['name']+'.png');mask=mask if mask.is_file() else root/'train/masks'/(Path(q['name']).stem+'.png')
  if not mask.is_file():continue
  I=np.array(Image.open(img).convert('RGB'));A=np.array(Image.open(mask).convert('L').resize((I.shape[1],I.shape[0])))
  # Erode semantic matte boundary before use, no exterior invented.
  alpha=np.clip((distance_transform_edt(A>128)-1)/4,0,1).astype('f4')
  K=np.array(q['K']);R=Rotation.from_quat(np.roll(np.array(q['quatWXYZ']),-1)).as_matrix();C=np.array(q['cameraWorldM'])
  assets.append((C,R,K,I,alpha))
 for z in [-160.,100.,229.18]:
  C,P,S,gate=geometry(z);colors=[];ws=[]
  for SC,R,K,I,A in assets:
   v=(P-SC)@R.T;d=v[:,:,2];u=K[0,0]*v[:,:,0]/np.maximum(d,.01)+K[0,2]-.5;vv=K[1,1]*v[:,:,1]/np.maximum(d,.01)+K[1,2]-.5
   ok=(d>300)&(u>=0)&(u<I.shape[1]-1)&(vv>=0)&(vv<I.shape[0]-1)
   alpha=bilinear(A,u,vv)*ok
   if (alpha>.3).sum()<100:continue
   color=bilinear(I,u,vv).astype('f4')/255.
   weight=alpha/(np.linalg.norm(SC-C)+15.)**1.8
   colors.append(color);ws.append(weight)
  if not colors:continue
  A=np.stack(colors);w=np.stack(ws);best=w.argmax(0);Y,X=np.indices(best.shape);sharp=A[best,Y,X];peak=w.max(0)
  # Native nearest-source color, no blending across disagreeing building edges.
  dif=abs(A-sharp).mean(-1);w=w*(dif<.07);count=(w>1e-6).sum(0)
  rgb=.80*sharp+.20*(A*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8);alpha=np.uint8(np.where(gate&(peak>1e-6),np.where(count>=2,255,145),0))
  # Upper city mask; prevent any source-ground spill below actual horizon.
  alpha[V>int(cy)+12]=0
  rgb=np.uint8(np.clip(rgb,0,1)*255+.5);name=f'{mode}-{z:g}';Image.fromarray(np.dstack([rgb,alpha])).save(out/(name+'-rgba.png'));np.savez_compressed(out/(name+'-geometry-private.npz'),worldX=P[...,0].astype('f4'),support=S,origin=C,focal=f,cy=cy)
  results.append(dict(mode=mode,stationZ=z,trainSourceCount=len(assets),contributingSources=len(colors),observedPixels=int((alpha>0).sum()),twoPlusSources=int((alpha==255).sum()),geometrySupportPixels=int(((alpha>0)&(S>0)).sum()),resolution=[W,H]))
  print(results[-1],flush=True)
(out/'report-private.json').write_text(json.dumps({'cases':results,'limits':'CPU sharp reference-preparation only; gate with local independent dusk silhouette; no broad averaging. Geometric inference from dusk depth proxy, calibrated alt color; no actual new rendering or quality claim; private original photos and camera records not published.'},indent=2))
