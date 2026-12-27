"""Conservative native-view foliage depth for the southern roadside, no scene edits.
Training 63/64/67/68; independently reserved whole views 62/69/70. 
This produces measured photometric samples and a patch-supported canopy envelope, not trunks.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,binary_closing,binary_opening,binary_fill_holes,binary_dilation,label
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');B=J/'signal-south-orient-hotel-1759';O=J/'signal-south-roadside-canopy-1761';O.mkdir(exist_ok=True)
a=json.load(open(B/'orient-context-public.json'));cams={q['row']:q for q in a['views']};train=[63,64,67,68];reserve=[62,69,70]
# Conservative source-only image window; broad lower roadway and moving vehicles excluded.
# Green foliage chromaticity + local morphology forms the actual masks.
polys={i:[[180,609],[270,530],[370,490],[455,460],[535,430],[650,385],[770,345],[950,325],[1097,345],[1097,680],[180,680]]for i in train+reserve}
def cam(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['F'],(q['W']-1)/2,(q['H']-1)/2
basis={i:cam(i)for i in train+reserve}
def project(i,V):
 C,f,r,u,F,x,y=basis[i];v=V-C;z=v@f;return np.stack([x+F*(v@r)/z,y-F*(v@u)/z],-1),z
def ray(i,xy):
 C,f,r,u,F,x,y=basis[i];v=f+(xy[...,0,None]-x)/F*r-(xy[...,1,None]-y)/F*u;return C,v/np.linalg.norm(v,axis=-1,keepdims=True)
imgs={};masks={};gray={}
for i in train+reserve:
 im=Image.open(B/f'source{i}-orient-private.jpg').convert('RGB');rgb=np.asarray(im,dtype=np.float32);imgs[i]=rgb;R,G,Bb=rgb.transpose(2,0,1)
 m=Image.new('L',im.size);ImageDraw.Draw(m).polygon(polys[i],fill=1);m=np.asarray(m)>0
 green=(G>=17)&(G<=126)&(R>=10)&(R<=137)&(G>=R*.96+1)&(G>=Bb*1.23+4)&(Bb<94)
 mask=binary_opening(m&green,iterations=1);mask=binary_closing(mask,iterations=3);mask=binary_dilation(mask,iterations=1)&m
 masks[i]=mask;gray[i]=rgb@np.array([.30,.59,.11],np.float32)
 Image.fromarray(mask.astype(np.uint8)*255).save(O/f'mask-{i}-private.png')
 print('mask',i,int(mask.sum()),flush=True)
off=np.array([(x,y)for y in range(-3,4)for x in range(-3,4)],np.float32)
def sample(i,xy,scale=1):
 q=xy[...,None,:]+off*np.asarray(scale)[...,None,None]
 return map_coordinates(gray[i],[q[...,1],q[...,0]],order=1,mode='nearest')
def ncc(a,b):
 a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True);return np.sum(a*b,axis=-1)/(np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))+1e-5)
depths=np.arange(12.,155.,.65,dtype=np.float32)
rows=[];refs=[];scores=[];margins=[]
for i in train:
 yy,xx=np.where(masks[i]);keep=(xx%8==0)&(yy%8==0);xy=np.stack([xx[keep],yy[keep]],-1);C,rr=ray(i,xy);others=[j for j in train if abs(i-j)>=3];assert len(others)>=2
 for p in range(0,len(xy),24):
  pts=xy[p:p+24];rays=rr[p:p+24];Q=C[None,None,:]+rays[:,None,:]*depths[None,:,None]
  # West of walking trajectory and south of current cell; positive canopy height only.
  bounds=(Q[...,0]>125)&(Q[...,0]<210)&(Q[...,1]>-.3)&(Q[...,1]<19)&(Q[...,2]>540)&(Q[...,2]<700)&(Q[...,0]<C[0]-2)
  ref=sample(i,pts.astype(float));tex=np.std(ref,axis=-1)>3
  _,z0=project(i,Q);res=[]
  for j in others:
   uv,z=project(j,Q);ix=np.rint(uv).astype('i4');ok=(ix[...,0]>=4)&(ix[...,0]<1096)&(ix[...,1]>=4)&(ix[...,1]<846);yy0=np.clip(ix[...,1],0,849);xx0=np.clip(ix[...,0],0,1099);ok&=masks[j][yy0,xx0]&bounds
   score=ncc(ref[:,None,:],sample(j,uv,np.clip(z0/z,.6,1.7)));score[~ok]=-1;res.append(score)
  A=np.stack(res);s=A.mean(0);best=s.argmax(1);p0=np.arange(len(pts));peak=s[p0,best];dd=depths[best];alt=np.where(np.abs(depths[None,:]-dd[:,None])>3.2,s,-1).max(1)
  good=tex&(peak>.76)&((peak-alt)>.045)&np.all(A[:,p0,best]>.69,axis=0)
  # Each match's independent maximum must not be far from the joint depth.
  for Z in A:good&=np.abs(depths[Z.argmax(1)]-dd)<2.9
  sel=np.flatnonzero(good)
  if len(sel):
   rows.extend(Q[sel,best[sel]].tolist());refs.extend([i]*len(sel));scores.extend(peak[sel].tolist());margins.extend((peak-alt)[sel].tolist())
 print('reference',i,'total',len(rows),flush=True)
P=np.asarray(rows);R=np.asarray(refs);np.savez_compressed(O/'raw-depth-private.npz',P=P,ref=R,score=scores,margin=margins)
assert len(P)>20
T=cKDTree(P);good=np.array([any(R[j]!=R[k]for j in T.query_ball_point(p,1.4))for k,p in enumerate(P)]);p=P[good];r=R[good];assert len(p)>10;print('cross reference',len(p),p.min(0),p.max(0),flush=True)
dx=.55;lo=np.floor((p.min(0)-1.6)/dx)*dx;hi=np.ceil((p.max(0)+1.6)/dx)*dx
X,Y,Z=np.meshgrid(*[np.arange(l,h+dx*.25,dx)for l,h in zip(lo,hi)],indexing='ij');shape=X.shape;V=np.stack([X,Y,Z],-1).reshape(-1,3);dist=cKDTree(p).query(V)[0];votes=np.zeros(len(V),np.uint8)
for i in train:
 uv,z=project(i,V);ix=np.rint(uv).astype(int);ok=(ix[:,0]>=0)&(ix[:,0]<1100)&(ix[:,1]>=0)&(ix[:,1]<850);ids=np.flatnonzero(ok);votes[ids]+=masks[i][ix[ids,1],ix[ids,0]]
valid=(dist<=1.7)&(votes>=3)
lab,n=label(valid.reshape(shape));counts=np.bincount(lab.ravel());valid&=(lab.ravel()>0)&(counts[lab.ravel()]>=16)
v=V[valid];assert len(v)>20;np.savez_compressed(O/'supported-canopy-private.npz',P=v,spacingM=dx,votes=votes[valid],distanceToPatch=dist[valid],patchPoints=p,patchRef=r)
# Projection of support voxel blocks on wholly untrained photo views, not a render.
from scipy.spatial import ConvexHull
corners=np.array([[a,b,c]for a in [-.5,.5]for b in [-.5,.5]for c in [-.5,.5]])*dx
metrics={}
for i in train+reserve:
 im=Image.new('L',(1100,850));d=ImageDraw.Draw(im)
 for q in v:
  xy,z=project(i,q+corners)
  if z.min()>0:d.polygon([tuple(t)for t in xy[ConvexHull(xy).vertices]],fill=1)
 pred=np.asarray(im)>0;m=masks[i];inter=pred&m
 metrics[i]={'maskPixels':int(m.sum()),'projectedPixels':int(pred.sum()),'precision':float(inter.sum()/max(pred.sum(),1)),'recall':float(inter.sum()/max(m.sum(),1))}
 img=imgs[i].copy();img[m]=.65*img[m]+.35*np.array([30,230,50]);img[pred]=.55*img[pred]+.45*np.array([250,130,20]);Image.fromarray(img.astype('uint8')).save(O/f'projection-{i}-private.jpg')
comp=[]
for k in range(1,n+1):
 q=V[lab.ravel()==k]
 if len(q)>=16:comp.append({'voxels':len(q),'boundsXYZ':[q.min(0).tolist(),q.max(0).tolist()]})
out={'limits':'Native four-view conservative foliage patch stereo and supported envelope. Green semantic masks approximate; no actual tree trunks, roots, species or individual leaf shape measured. Need terrain/root and existing foliage overlap audit before any modeled tree addition. No scene changes.','training':train,'localReserves':reserve,'rawCrossCameraPatchCount':len(P),'crossReferencePatchCount':len(p),'voxelCount':len(v),'voxelSpacingM':dx,'boundsXYZ':[v.min(0).tolist(),v.max(0).tolist()],'components':comp,'projectionValidation':metrics}
(O/'south-canopy-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
