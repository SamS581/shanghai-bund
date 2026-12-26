"""Fixed upper-face dusk radiance for mapped/fit Raffles City twin towers.
Official 263m height, two 50-storey masses. Seven training views with
known-east roof camera registration; entire reserve images excluded.
Partial source colors, true physical façade grid handled separately."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,gaussian_filter
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');out=p/'raffles-atlas-1264';out.mkdir(exist_ok=True);r=json.load(open(p/'raffles-1246-private.json'));Q=json.load(open(p/'registration-1247-private.json'))['trainingViews'];top=r['topY'];base=-3.4
I=[np.array(Image.open(p/(q['name']+'-private.png')).convert('RGB'),'f4')/255 for q in Q];rows=[]
def project(P,q):
 a=(P-np.array(q['C']))@np.array(q['R']).T;h,w=q['shape'];return a[...,:2]/np.maximum(a[...,2,None],.1)*q['F']+[w/2,h/2],a[...,2]
for name in ['east','west']:
 V=np.array(r[name]);center=V.mean(0)
 for k in range(len(V)):
  A,B=V[k],V[(k+1)%len(V)];edge=B-A;L=float(np.linalg.norm(edge));t=edge/L;n=np.array([-t[1],t[0]])
  if np.dot(n,(A+B)/2-center)<0:n=-n
  c3=np.array([(A[0]+B[0])/2,170.,(A[1]+B[1])/2]);C=np.array([q['C'] for q in Q]);sense=(C-c3)[:,[0,2]]@n
  if max(sense)<0:continue
  W=max(16,int(np.ceil(L*4)));H=768;u=(np.arange(W)+.5)/W;v=(np.arange(H)+.5)/H;U,Y=np.meshgrid(u,top-v*(top-base));P=np.stack([A[0]+edge[0]*U,Y,A[1]+edge[1]*U],-1);PN=np.array([n[0],0,n[1]])
  pix=[];weights=[];srcRows=[]
  for q,im in zip(Q,I):
   uv,z=project(P,q);direction=np.array(q['C'])-P;direction/=np.linalg.norm(direction,axis=-1,keepdims=True);inc=direction@PN;hh,ww=im.shape[:2];col=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   # Reject strongly sky-colored low-contrast pixels near silhouette; exclude
   # lower mass occlusion, explicit upper source support only.
   sky=(col[...,2]>col[...,0]+.09)&(col[...,2]>col[...,1]+.025)&(col[...,0]>.38);ok=(inc>.22)&(Y>54)&(Y<top-1.4)&(U>.025)&(U<.975)&(z>1)&(uv[...,0]>1)&(uv[...,0]<ww-2)&(uv[...,1]>1)&(uv[...,1]<hh-2)&~sky
   # Reject actual ray intersections with the other convex footprint if
   # the neighboring twin occludes this wall, based on convex horizontal hull.
   other=np.asarray(r['west' if name=='east' else 'east']);hull=cv2.convexHull(other.astype('f4')).reshape(-1,2);oC=np.array(q['C'])[[0,2]];D=P[...,[0,2]]-oC;near=np.zeros(Y.shape,'f4');far=np.ones(Y.shape,'f4')*2.;valid=np.ones(Y.shape,bool)
   cc=hull.mean(0)
   for h in range(len(hull)):
    a0,b0=hull[h],hull[(h+1)%len(hull)];e0=b0-a0;nn=np.array([e0[1],-e0[0]])
    if np.dot(nn,cc-a0)>0:nn=-nn
    F0=np.dot(nn,a0-oC);dv=D@nn;good=np.abs(dv)>1e-8;param=F0/np.where(good,dv,1.);near=np.where(good&(dv<0),np.maximum(near,param),near);far=np.where(good&(dv>0),np.minimum(far,param),far);valid&=good|(F0>=0)
   # If ray enters other tower first and at valid vertical height, the source
   # pixel cannot safely be assigned to this farther tower.
   yOther=q['C'][1]+near*(Y-q['C'][1]);occ=valid&(near<far)&(near>.001)&(near<.995)&(yOther>base)&(yOther<top)
   ok&=~occ;w=np.maximum(inc,0)**3*ok;pix.append(col);weights.append(w);srcRows.append({'source':q['name'],'supported':int(ok.sum())})
  c=np.asarray(pix);w=np.asarray(weights);m=w>0;count=m.sum(0);avg=(c*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8);agree=(np.abs(c-avg).mean(-1)<.21)&m;w*=agree;ok=(agree.sum(0)>=2)&(w.sum(0)>1e-7);ok=minimum_filter(ok.astype('u1'),size=3)>0;avg=(c*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8)
  # A principal source preserves the actual photographed window edges; use
  # consistent fallback only where it lacks support. Choose by supported
  # incidence across this physical face, never by held-out pixels.
  principal=int(w.sum(axis=(1,2)).argmax());best=w.argmax(0);idx=np.where(w[principal]>0,principal,best);sharp=np.take_along_axis(c,idx[None,...,None],axis=0)[0]
  rgb=.82*sharp+.18*avg;rgba=np.uint8(np.clip(np.concatenate([rgb,ok[...,None]],-1)*255,0,255));namefile=f'{name}-face-{k}-rgba.png';Image.fromarray(rgba).save(out/namefile);rows.append({'tower':name,'face':k,'lengthM':L,'textureSize':[W,H],'twoViewTexels':int(ok.sum()),'totalTexels':W*H,'file':namefile,'sourceSupport':srcRows,'principalTrainingView':Q[principal]['name']})
(out/'atlas-1264-public.json').write_text(json.dumps({'rows':rows,'twoViewSupportedTotal':sum(z['twoViewTexels'] for z in rows),'limits':'Fixed upper/middle-face dusk color on approximate mapped world geometry; opposing tower visibility gated. Principal training photo retains high-frequency window contrast; independent corroboration required. Extended down to 54m, lower surfaces still modeled. No whole-photo reserve pixels.'},indent=2));print('Raffles',len(rows),sum(z['twoViewTexels'] for z in rows),flush=True)
