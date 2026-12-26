"""Continuous photographic pavement atlas candidate along refined west
camera route toward Jinling ferry, source-supported texels only.
Local height profile 1570, actual camera path chart, semantic ground/
static masks, robust agreement between >=3 training photographs.
Whole-photo appearance reserves excluded. No navigability claim."""
import cv2,numpy as np,json,time,math,warnings
from pathlib import Path
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-ground-atlas-1571';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));z=np.load(S/'west-full-corrected-1559-private.npz');C=z['C'].astype('f4');R=z['R'].astype('f4');g=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');path=g['cameraPath'];ss=g['cameraStation'];st=g['station'];yy=g['smoothedY'];files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};assert [q['id']for q in cam]==json.load(open(M/'camera-order-1564-private.json'));cv2.setNumThreads(2)
pitch=.05;half=8.;width=int(2*half/pitch);length=int(np.floor(ss[-1]/pitch));A=np.zeros((length,width,4),'u1');N=np.zeros((length,width,3),'u1');SUP=np.zeros((length,width),'u1');GEO=np.zeros((length,width),'u1')
@lru_cache(maxsize=7)
def img(i):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2);assert im is not None
 l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);good=(l<2)&(m>0);return im,good.astype('u1')
def chart(s,l):
 x=np.interp(s,ss,path[:,0]);z=np.interp(s,ss,path[:,1]);ds=2.0;x1=np.interp(np.clip(s+ds,0,ss[-1]),ss,path[:,0]);x0=np.interp(np.clip(s-ds,0,ss[-1]),ss,path[:,0]);z1=np.interp(np.clip(s+ds,0,ss[-1]),ss,path[:,1]);z0=np.interp(np.clip(s-ds,0,ss[-1]),ss,path[:,1]);d=np.maximum(np.hypot(x1-x0,z1-z0),1e-6);u=-(z1-z0)/d;v=(x1-x0)/d
 return np.stack([x+u*l,np.interp(s,st,yy),z+v*l],-1).astype('f4')
def proj(P0,i):
 im,m=img(i);q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);u=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi;H,W=im.shape[:2];x=(u*W-.5).astype('f4');y=(v*H-.5).astype('f4');col=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;H,W=m.shape;mx=(u*W-.5).astype('f4');my=(v*H-.5).astype('f4');ok=(cv2.remap(m,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0)&(d>2.8)&(d<14.)&(C[i,1]-P0[...,1]>2.8)&(C[i,1]-P0[...,1]<6.1)&(col.max(-1)<.99);w=np.where(ok,((C[i,1]-P0[...,1])/np.maximum(d,1))**2/np.maximum(d,1),0.);return col,w
rows=[];start=time.time()
for lo in range(0,length,120):
 hi=min(lo+120,length);s=(np.arange(lo,hi,dtype='f4')+.5)*pitch;l=-half+(np.arange(width,dtype='f4')+.5)*pitch;S,L=np.meshgrid(s,l,indexing='ij');P0=chart(S,L);mid=float((s[0]+s[-1])/2);ids=[int(i)for i in np.argsort(abs(ss-mid))if abs(ss[i]-mid)<19][:9];V=[];W0=[]
 for i in ids:
  q,w=proj(P0,i);V.append(q);W0.append(w)
 V=np.array(V);W0=np.array(W0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(np.where(W0[...,None]>0,V,np.nan),axis=0)
 med=np.nan_to_num(med);err=np.max(abs(V-med),axis=-1);agree=(err<.105)&(W0>0);num=agree.sum(0);ok=num>=3;w=W0*agree
 # Blend near agreeing images, preserve actual source detail instead
 # of broad blur, confidence separate from fill.
 weighted=np.sum(V*w[...,None],axis=0)/np.maximum(w.sum(0)[...,None],1e-8);best=w.argmax(0);pick=np.take_along_axis(V,best[None,:,:,None],0)[0];rgb=.65*pick+.35*weighted;rgb[~ok]=0;A[lo:hi,:,:3]=(rgb*255).clip(0,255).astype('u1');A[lo:hi,:,3]=ok.astype('u1')*255;SUP[lo:hi]=num
 j=W0.argmax(0);nearest=np.take_along_axis(V,j[None,:,:,None],0)[0];N[lo:hi]=(nearest*255).clip(0,255).astype('u1');GEO[lo:hi]=(W0.max(0)>0).astype('u1')*255
 rows.append({'stationM':mid,'sourceViews':len(ids),'supportedTexels':int(ok.sum()),'sourcePixels':int(np.sum(W0.max(0)>0))});print('atlas',len(rows),rows[-1],round(time.time()-start,1),flush=True)
cv2.imwrite(str(D/'full-west-dusk-atlas-private.png'),A);cv2.imwrite(str(D/'full-west-nearest-private.png'),N);cv2.imwrite(str(D/'full-west-contributors-private.png'),SUP);cv2.imwrite(str(D/'full-west-any-support-private.png'),GEO)
# Physical continuous ground strip candidate with metric UV values.
smesh=np.linspace(0,length*pitch,int(np.ceil(length*pitch/.5))+1);lmesh=np.linspace(-half,half,33);S,L=np.meshgrid(smesh,lmesh,indexing='ij');P0=chart(S,L);V=P0.reshape(-1,3);uv=np.stack([(L+half)/(2*half),1-S/(length*pitch)],-1).reshape(-1,2);F=[]
for i in range(len(smesh)-1):
 for j in range(len(lmesh)-1):
  q=i*len(lmesh)+j;F.extend([(q,q+len(lmesh),q+1),(q+1,q+len(lmesh),q+len(lmesh)+1)])
np.savez_compressed(D/'full-west-ground-mesh-private.npz',V=V,F=np.array(F,'i4'),uv=uv,stations=smesh,lateral=lmesh)
rep={'cameraNetworkLengthM':float(ss[-1]),'atlasLengthM':float(length*pitch),'atlasWidthCandidateM':2*half,'texelPitchM':pitch,'atlasSize':[width,length],'sourceSupportedTexels':int((A[...,3]>0).sum()),'sourceSupportedAreaM2':float((A[...,3]>0).sum()*pitch*pitch),'anySingleSourceAreaM2':float((GEO>0).sum()*pitch*pitch),'meanContributorsSupported':float(SUP[A[...,3]>0].mean()),'meshVertices':len(V),'meshTriangles':len(F),'rows':rows,'limits':'Curvilinear chart follows camera path; atlas area uses nominal chart area, not surveyed projected physical area. Ground profile fitted by source image agreement and independent geometry reserve, pose/semantic masks uncertain. Three training color agreeing observations required, no holdout images in bake. Source appearance dusk, not physical albedo. Chart width not walkable area.'}
(D/'full-west-atlas-1571-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='rows'},flush=True)
