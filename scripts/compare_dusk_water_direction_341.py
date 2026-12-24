"""Compare current world-point water projection with a directional
far-reflection approximation using exact released textures and shader
weights. Choose mix on training-only leave-source-out photos, then
evaluate on entire withheld panoramas. No appearance assets from holdouts."""
import json,functools
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
root=Path('release335/Full-scene');env=json.load(open(root/'scene-manifest.json'))['environment'];S=320;out=Path('dusk-water-direction-341');out.mkdir(exist_ok=True)
P0=json.load(open('capture/poses.json'))['poses'];train=sorted([q for q in P0 if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);held=sorted([q for q in P0 if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2])
water=np.array(Image.open(root/env['waterTileFile']).convert('RGB'),'f4')/255;sky=np.array(Image.open(root/env['skyFile']).convert('RGB'),'f4')/255;coeff=np.array(env['nearWaterFit']['coefficients']);tileMean=np.array(env['nearWaterFit']['tileMeanRGB'])
bank=np.array(env['oppositeBankProfile'])
def ss(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def uv(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*h-.5).astype('f4')
def sam(I,r):
 u,v=uv(r,I.shape[1],I.shape[0]);return cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
@functools.lru_cache(maxsize=12)
def tex(file):
 return np.array(Image.open(root/file).convert('RGBA'),'f4')/255
def run(q,mixes):
 C=np.array(q['cameraLocalM']);fw=np.array([1.,-.13,0.]);fw/=np.linalg.norm(fw);R=np.stack([[0,0,1],-np.cross([0,0,1],fw),fw]);f=S/2/np.tan(np.deg2rad(75/2));yy,xx=np.mgrid[0:S,0:S].astype('f4');ray=np.stack([(xx+.5-S/2)/f,(yy+.5-S/2)/f,np.ones_like(xx)],-1)@R;d=ray/np.linalg.norm(ray,axis=-1,keepdims=True)
 distY=(-5.6-C[1])/np.minimum(d[...,1],-1.e-6);P=C+distY[...,None]*d;dist=np.linalg.norm(P[...,::2]-C[::2],axis=-1);r=d@np.array(q['rotationCameraToWorld']);I=np.array(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'),'f4')/255;ref=sam(I,r)
 lab=np.array(Image.open(Path('capture')/q['role']/(q['id']+'-labels.png')));u,v=uv(r,lab.shape[1],lab.shape[0]);L=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 eligible=(d[...,0]>.40)&(d[...,1]<-.012)&(dist>40)&(dist<450)&(P[...,0]<np.interp(P[...,2],bank[:,0],bank[:,1])-20)&np.isin(L,[0,1,9,255])&(dyn==0)
 eligible=cv2.erode(np.uint8(eligible),np.ones((5,5),'u1'))>0
 # Exact fallback; y texture UV corresponds bottom-up GL.
 rip=cv2.remap(water,((P[...,0]/6.5)%1*water.shape[1]-.5).astype('f4'),((1-P[...,2]/6.5%1)*water.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);reflected=d.copy();reflected[...,1]=abs(reflected[...,1]);refl=sam(sky,reflected)
 mixF=ss(55,300,dist)[...,None];fallback=rip*(1-mixF)+(rip*.75*.58+refl*.67*.42)*mixF
 n=abs(d[...,1]);vv=d[...,2];z=np.clip((C[2]-40)/260,-1,1);F=np.stack([np.ones_like(n),n,n*n,vv,vv*vv,n*vv,np.full_like(n,z),n*z],-1);fit=np.clip(F@coeff+(rip-tileMean)*.65,0,1);w=ss(13,18,dist)*(1-ss(54,90,dist))*ss(.38,.55,d[...,0]);fallback=fallback*(1-w[...,None])+fit*w[...,None]
 sources=sorted([s for s in env['waterSources'] if s['id']!=q['id']],key=lambda x:abs(x['cameraWorldM'][2]-C[2]))[:3]
 predictions=[]
 for k in mixes:
  arr=[];weight=[]
  for s in sources:
   Cs=np.array(s['cameraWorldM']);delta=P-Cs;di=np.linalg.norm(delta[...,::2],axis=-1);w0=delta/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-5)
   # Far virtual reflection direction with approximate 900m skyline parallax.
   vfar=C+d*900-Cs;vfar/=np.linalg.norm(vfar,axis=-1,keepdims=True);alpha=k*ss(40,100,dist);wn=w0*(1-alpha[...,None])+vfar*alpha[...,None];wn/=np.linalg.norm(wn,axis=-1,keepdims=True);A=sam(tex(s['file']),wn@np.array(s['rotationCameraToWorld']));wa=ss(38,65,di)*(1-ss(480,610,di))*ss(.20,.45,wn[...,0])*ss(.006,.016,-wn[...,1])*ss(.95,.995,A[...,3]);arr.append(A[...,:3]);weight.append(wa)
  col=np.stack(arr);wa=np.stack(weight);ab=np.minimum(wa[0],wa[1])*(1-ss(.035,.13,np.max(abs(col[0]-col[1]),axis=-1)));ac=np.minimum(wa[0],wa[2])*(1-ss(.035,.13,np.max(abs(col[0]-col[2]),axis=-1)));bc=np.minimum(wa[1],wa[2])*(1-ss(.035,.13,np.max(abs(col[1]-col[2]),axis=-1)));den=2*(ab+ac+bc);actual=((col[0]+col[1])*ab[...,None]+(col[0]+col[2])*ac[...,None]+(col[1]+col[2])*bc[...,None])/np.maximum(den[...,None],1.e-5);sup=np.maximum(ab,np.maximum(ac,bc));blend=ss(.08,.65,sup)*ss(24,65,dist);single=(col*wa[...,None]).sum(0)/np.maximum(wa.sum(0)[...,None],1.e-5);singleW=.35*np.clip(wa.sum(0),0,1)*(1-blend);res=(fallback*(1-blend[...,None])+actual*blend[...,None])*(1-singleW[...,None])+single*singleW[...,None];predictions.append(res)
 return ref,eligible,predictions
mix=[0,.25,.5,.75,1.];fit=[]
for k in [12,32,52,72,92,112,132]:
 q=train[k];ref,mask,P=run(q,mix);res=[float(abs(p-ref)[mask].mean()) for p in P];fit.append({'trainOrdinal':k,'pixels':int(mask.sum()),'MAE':res});print('train',k,res,flush=True)
mean=np.mean([q['MAE'] for q in fit],axis=0);best=mix[int(np.argmin(mean))];print('training best',best,mean,flush=True)
results=[];grid=Image.new('RGB',(960,7*343),'#222')
for j,k in enumerate([2,5,9,13,17,21,25]):
 q=held[k];ref,mask,P=run(q,[0,best]);res=[float(abs(p-ref)[mask].mean()) for p in P];results.append({'holdoutOrdinal':k,'pixels':int(mask.sum()),'MAE':res});print('held',k,res,flush=True)
 for i,(im,lab) in enumerate(zip([ref,*P],['Actual whole-photo holdout','Current projection',f'Directional mix {best:g}'])):
  a=np.where(mask[...,None],im,.16);grid.paste(Image.fromarray(np.uint8(np.clip(a,0,1)*255)),(i*320,j*343+20));ImageDraw.Draw(grid).text((i*320+5,j*343+3),lab,fill='white')
grid.save(out/'water-direction-heldouts.jpg',quality=93)
report={'mixOptions':mix,'trainingLeaveSourceOut':fit,'trainingMeanMAE':mean.tolist(),'selectedMixFromTraining':best,'holdouts':results,'heldMeanMAE':np.mean([r['MAE'] for r in results],axis=0).tolist(),'limits':'CPU implementation of released water shader at actual source-camera viewpoints and fixed eligible water pixels. Approximate distant virtual reflections, no whole-photo holdout used to choose fit. Actual browser QA still needed; physical wave and moving boat appearance not validated.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
