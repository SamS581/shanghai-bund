"""Test local lower terrace plane at a manually triangulated bin-base
height. Height is a candidate for flat patches only, not a survey. Use
static road/sidewalk/terrain masks; separated training camera groups,
no appearance reserves. Thin source-textured geometry only on supported
or independently repeated texels, not a continuous walk."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import cv2,numpy as np,json,time
from pathlib import Path
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'signal-lower-terrace-1605';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));a=np.load(S/'west-full-corrected-1559-private.npz');C=a['C'].astype('f4');R=a['R'].astype('f4');files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')}
z=json.load(open(P/'signal-lower-landscape-1602/lower-fixture-measurements-public.json'))['features'];Y=float(z['bin_base_left']['xyz'][1]);step=.075;xx=np.arange(171.,206.,step,dtype='f4');zz=np.arange(511.,565.,step,dtype='f4');X,Z=np.meshgrid(xx,zz);shape=X.shape;cv2.setNumThreads(2);V=np.stack([X,np.full_like(X,Y),Z],-1)
G=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');dist=cKDTree(G['cameraPath']).query(V[:,:,[0,2]].reshape(-1,2))[0].reshape(shape);eligible=dist>4.
A=[58,62,66,70,74];B=[60,64,68,72,76];W,H=1920,960;data=[]
def project(i):
 Q=(V-C[i])@R[i];d=np.linalg.norm(Q,axis=-1);u=(np.mod(np.arctan2(Q[...,0],-Q[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(Q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi)*H-.5).astype('f4');return u,v,d
for i in A+B:
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);l=cv2.resize(l,(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST)>0
 u,v,d=project(i);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;l2=cv2.remap(np.where(m&np.isin(l,[0,1,9]),np.where(l==9,9,0),255).astype('u1'),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);l2=np.where(eligible&(d>6)&(d<50),l2,255).astype('u1');data.append((rgb,l2));print('camera',i,'eligible',int((l2<10).sum()),flush=True)
rgb=np.array([x[0]for x in data]);lab=np.array([x[1]for x in data])
def group(a,b):
 r=rgb[a:b];l=lab[a:b];c0=(l==0).sum(0);c9=(l==9).sum(0);s=np.where(c9>c0,9,0).astype('u1');sel=l==s;cnt=sel.sum(0);col=np.sum(r*sel[...,None],axis=0)/np.maximum(cnt[...,None],1);dev=np.mean(abs(r-col),axis=-1);ok=sel&(dev<.105);n=ok.sum(0);cc=np.sum(r*ok[...,None],axis=0)/np.maximum(n[...,None],1);return cc,s,n
a,sa,na=group(0,len(A));b,sb,nb=group(len(A),len(A)+len(B));d=np.mean(abs(a-b),axis=-1);ok=(na>=2)&(nb>=2)&(sa==sb)&(d<.085);color=(a*na[...,None]+b*nb[...,None])/np.maximum((na+nb)[...,None],1);tex=np.concatenate([np.clip(color*255+.5,0,255).astype('u1'),(ok.astype('u1')*255)[...,None]],-1)
# Small supported components only. Reject isolated speckle and preserve true alpha.
n,l,stats,_=cv2.connectedComponentsWithStats(ok.astype('u1'),8);area=stats[:,4];keep=np.flatnonzero((area>=24)&(np.arange(len(area))>0));ok=np.isin(l,keep);tex[...,3]=ok.astype('u1')*255;cv2.imwrite(str(D/'lower-terrace-atlas-private.png'),tex)
# Mesh blocks: require >=65% support within 8x8 texels on each block.
s0=8;hh,ww=shape;vv=[];ff=[];uv=[];covered=0
for y in range(0,hh-s0,s0):
 for x in range(0,ww-s0,s0):
  z=ok[y:y+s0,x:x+s0]
  if z.mean()<.65:continue
  # Retain physical support quadrilateral; alpha only photo support, not transparent ground.
  # To avoid unsupported full quad, subdivide into 2x2 texel microtiles.
  for j in range(y,y+s0,2):
   for i in range(x,x+s0,2):
    if not ok[j:j+2,i:i+2].all():continue
    base=len(vv);coords=[(j,i),(j+2,i),(j+2,i+2),(j,i+2)];vv.extend([[float(xx[c]),Y+.012,float(zz[r])]for r,c in coords]);uv.extend([[c/(ww-1),1-r/(hh-1)]for r,c in coords]);ff.extend([[base,base+1,base+2],[base,base+2,base+3]]);covered+=4
np.savez_compressed(D/'lower-terrace-mesh-private.npz',vertices=np.array(vv,dtype='f4').reshape(-1,3),triangles=np.array(ff,'i4').reshape(-1,3),uv=np.array(uv,'f4').reshape(-1,2))
rep={'fixedCandidateYFromBinBaseM':Y,'trainingBakeViews':len(A),'disjointTrainingValidationViews':len(B),'texelStepM':step,'acceptedTwoGroupTexels':int(ok.sum()),'acceptedRoadOrSidewalkTexels':int((ok&(sa==0)).sum()),'acceptedTerrainTexels':int((ok&(sa==9)).sum()),'medianTwoGroupRgbMAE':float(np.median(d[ok]))if ok.any()else None,'meshTriangles':len(ff),'supportedMeshAreaM2':covered*step*step,'limits':'Plane assumes constant bin-base height; observed two independent training subsets not whole-photo holdout. Patch coverage only. Texture uses source appearance color, not albedo or verified terrain geometry; no path certification.'};(D/'lower-terrace-1605-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
