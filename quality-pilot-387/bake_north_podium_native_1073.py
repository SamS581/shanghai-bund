"""Coherent native texture candidate on proposed podium/upper solid geometry.
Use seven training crops, exact candidate city subset z-buffer visibility,
building masks and at least one nearby independently stereo-supported depth
sample. Fixed whole-face primary, secondary agreement. No reserve use."""
import json,numpy as np,cv2,struct,subprocess
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,minimum_filter
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'geometry-audit-1061';out=d/'podium-native-1073';out.mkdir(exist_ok=True)
G=json.load(open(p/'actual-north-context-1029-private.json'));oid=next(i for i,q in enumerate(G) if '1561003242' in q['object']);V=[q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'];P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];geom=json.load(open(d/'podium-tower-1062-geometry-private.json'));N=len(V);H,W=V[0]['shape'];F=V[0]['F'];boxfaces=[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
tri=[]
for i,o in enumerate(G):
 if i==oid:obs=[(np.asarray(geom[n],np.float32),boxfaces) for n in ('podium','tower')]
 else:obs=[(np.asarray(o['V'],np.float32),o['F'])]
 for v,fs in obs:
  for f in fs:
   for j in range(1,len(f)-1):tri.append((v[f[0]],v[f[j]],v[f[j+1]],i))
fi=out/'raster-input-private.bin';fo=out/'raster-output-private.bin'
with open(fi,'wb') as f:
 f.write(struct.pack('iiiif',len(tri),N,W,H,F))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in V:f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes())
subprocess.run(['/tmp/raster-city-975',str(fi),str(fo)],check=True)
yy,xx=np.mgrid[:H,:W];ray0=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1)
with open(fo,'rb') as f:
 for q in V:
  q['idMap']=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);q['candidateDepth']=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W)
  a=ray0@np.asarray(q['R']);a/=np.linalg.norm(a,axis=-1,keepdims=True);cam=min(P,key=lambda s:np.linalg.norm(np.array(s['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(cam['cameraLocalM'])-q['C'])<.1;a=a@np.asarray(cam['rotationCameraToWorld'])
  u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/train')/(cam['id']+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];q['build']=minimum_filter((L0==2).astype('u1'),size=3)>0;q['photo']=np.asarray(Image.open(p/(q['name']+'-private.png')).convert('RGB')).astype('f4')/255.
  dep=p.parent/'north-city-native-1023'/(q['name']+'-depth-private.npz')
  if dep.exists():
   D=np.load(dep);supported=D['crossSupported'];dist,loc=distance_transform_edt(~supported,return_indices=True);q['stereoDist']=dist;q['stereoDepth']=D['depth'][tuple(loc)]
  else:q['stereoDist']=np.full((H,W),1e9);q['stereoDepth']=np.zeros((H,W))
rows=[]
for volume in ['podium','tower']:
 pts=np.asarray(geom[volume]);center=pts.mean(0)
 for fi in range(2,6):
  f=boxfaces[fi];a=pts[list(f)];O=a[0];T=a[1]-O;U=a[3]-O;L=np.linalg.norm(T);height=np.linalg.norm(U);T/=L;U/=height;normal=np.cross(T,U);normal/=np.linalg.norm(normal)
  if np.dot(a.mean(0)-center,normal)<0:normal=-normal
  Wt=min(384,max(64,int(L*5)));Ht=min(384,max(64,int(height*4)));xx,yy=np.meshgrid((np.arange(Wt)+.5)/Wt,(np.arange(Ht)+.5)/Ht);pos=O+xx[...,None]*L*T+yy[...,None]*height*U
  A=[];G0=[];D0=[];weights=[]
  for q in V:
   r=(pos-q['C'])@np.asarray(q['R']).T;dep=r[...,2];uv=r[...,:2]/np.maximum(dep[...,None],.001)*F+[W/2,H/2];x=np.rint(uv[...,0]-.5).astype(int);y=np.rint(uv[...,1]-.5).astype(int);in0=(x>=0)&(x<W)&(y>=0)&(y<H)&(dep>80);x=np.clip(x,0,W-1);y=np.clip(y,0,H-1)
   ray=np.asarray(q['C'])-pos;facing=np.sum(ray*normal,axis=-1)/np.linalg.norm(ray,axis=-1);ok=in0&(facing>.24)&q['build'][y,x]&(q['idMap'][y,x]==oid)&(np.abs(q['candidateDepth'][y,x]-dep)<3.)
   depthok=ok&(q['stereoDist'][y,x]<5.5)&(np.abs(q['stereoDepth'][y,x]-dep)<np.maximum(8.,.04*dep))
   c=cv2.remap(q['photo'],uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   A.append(c);G0.append(ok);D0.append(depthok);weights.append(np.where(ok,facing/np.maximum(dep/600,.001)**2,0.))
  A=np.stack(A);G0=np.stack(G0);D0=np.stack(D0);weights=np.stack(weights);med=np.ma.median(np.ma.array(A,mask=np.broadcast_to(~G0[...,None],A.shape)),axis=0).filled(0)
  good=G0&(np.mean(np.abs(A-med[None]),axis=-1)<.115);valid=(good.sum(0)>=2)&(D0&good).any(0)
  primary=int(np.argmax((good&valid[None]).sum((1,2))));keep=good[primary]&valid;C=A[primary]
  count=int(keep.sum());coverage=count/(Wt*Ht);qualified=coverage>=.12 and count>=500
  rec={'volume':volume,'face':fi,'sizeM':[float(L),float(height)],'originM':O.tolist(),'axisU':T.tolist(),'axisV':U.tolist(),'normalWorld':normal.tolist(),'supportTexels':count,'coverage':coverage,'primaryTraining':V[primary]['name'],'qualified':qualified}
  if qualified:
   alpha=np.minimum(cv2.distanceTransform(keep.astype('u1'),cv2.DIST_L2,3)/2.,1.);name=f'{volume}-face-{fi}-1073-rgba-private.png';Image.fromarray(np.uint8(np.clip(np.concatenate([C,alpha[...,None]],-1)[::-1]*255,0,255))).save(out/name);rec['texture']=name
  rows.append(rec);print(volume,fi,count,round(coverage,3),qualified,flush=True)
report={'faces':rows,'qualifiedFaces':sum(q['qualified'] for q in rows),'corroboratedQualifiedTexels':sum(q['supportTexels'] for q in rows if q['qualified']),'limits':'Training photo fixed-face atlas on frozen proposed geometry. Candidate z-buffer subset, two-view color and at least one nearby independent supported stereo depth. No reserve images; actual render validation pending.'};(out/'report-1073-public.json').write_text(json.dumps(report,indent=2));print(report['qualifiedFaces'],report['corroboratedQualifiedTexels'],flush=True)
