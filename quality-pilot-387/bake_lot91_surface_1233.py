"""Static two-mode construction-stage radiance atlas, from seven original
promenade dusk crops and three native street training photographs. Site-
contained 1231 geometry fixed; only manually visible tower bands and
source-facing rays, no held-out image pixels or invented completed tower.
"""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,minimum_filter
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'lot91-1227';out=d/'atlas-1233';out.mkdir(exist_ok=True);r=json.load(open(d/'profile-1231-public.json'));cx,cz=r['centerXZ'];h0=r['wideBandBottomY'];h1=r['wideBandTopY'];h2=r['upperJacketY'];ht=r['estimatedCoreTopY'];r2,r1,r0=r['profileRadiiM']
# Profile rings are a conservative parametric approximation. Upper exposed
# core and thickness from source silhouette; lower shaft unobserved base.
levels=np.array([-3.4,h0-2,h0,h1,h1+2,h2,h2+2,ht]);radii=np.array([r0*.90,r0*.90,r0,r1,r1*.96,r2,r2*.92,r2*.87]);W,H=1024,1024;theta=(np.arange(W)+.5)*2*np.pi/W;Y=ht-(np.arange(H)+.5)*(ht+3.4)/H;R=np.interp(Y,levels,radii);X=cx+R[:,None]*np.cos(theta)[None,:];Z=cz+R[:,None]*np.sin(theta)[None,:];P=np.stack([X,np.broadcast_to(Y[:,None],X.shape),Z],-1);N=np.stack([np.broadcast_to(np.cos(theta),X.shape),np.zeros(X.shape),np.broadcast_to(np.sin(theta),X.shape)],-1)
qd=json.load(open(d/'views-private.json'));qst=json.load(open(p/'manifest-1216-private.json'))[:3];C={q['id']:q['metadata'] for q in json.load(open(p/'camera-calibration-1216-private.json'))}
# Source manual silhouette/row center at observed physical transitions.
# Ordered top of core, upper jacket, upper white band, lower white band.
dObs=np.array([[[368,420,315],[367,422,350],[361,428,440],[359,430,475]],[[366,417,315],[365,417,350],[356,425,437],[355,428,473]],[[370,419,314],[369,420,350],[360,428,437],[359,429,469]],[[370,415,311],[370,417,347],[368,428,430],[366,430,468]],[[369,418,311],[368,419,348],[359,425,425],[358,430,464]],[[385,439,308],[383,440,344],[380,445,425],[379,446,460]],[[396,443,306],[395,443,338],[390,449,417],[391,450,457]]],float)
sObs=np.array([[[576,607,176],[576,608,203],[574,609,238],[573,609,272]],[[627,660,174],[627,660,200],[625,659,231],[624,658,266]],[[498,533,134],[498,533,166],[496,534,213],[495,533,248]]],float)
Ys=np.array([h0,h1,h2,ht])
def get_dusk(q):
 im=np.array(Image.open(d/(q['name']+'-private.png')).convert('RGB'),'f4')/255;return im,np.array(q['C']),np.array(q['R']),q['F'],0.,0.
def get_street(q):
 c=C[q['id']];lon,lat=c['computed_geometry']['coordinates'];O=np.array([(lon-121.48613468)*95183.2,c.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);rot=cv2.Rodrigues(np.array(c['computed_rotation'],'f8'))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);f,k1,k2=c['camera_parameters'];im=np.array(Image.open(p/(q['id']+'-native.jpg')).convert('RGB'),'f4')/255;return im,O,rot,im.shape[1]*f,k1,k2
def pack(mode,queries,obs):
 source=[];weights=[];masks=[]
 for q,ob in zip(queries,obs):
  im,O,Rot,F,k1,k2=(get_dusk(q) if mode=='dusk' else get_street(q));hh,ww=im.shape[:2];s=ww/1024 if mode=='day' else 1.;ob=ob*s
  rr=(P-O)@Rot.T;uv=rr[...,:2]/np.maximum(rr[...,2,None],.1);r2p=(uv*uv).sum(-1);uv*=1+(k1*r2p+k2*r2p*r2p)[...,None];uv=uv*F+[ww/2,hh/2]
  a,b=uv[...,0].min(1),uv[...,0].max(1);u=(uv[...,0]-a[:,None])/np.maximum((b-a)[:,None],1e-5)
  x0=np.interp(Y,Ys,ob[::-1,0]);x1=np.interp(Y,Ys,ob[::-1,1]);yy=np.interp(Y,Ys,ob[::-1,2]);u0=x0[:,None]+u*(x1-x0)[:,None]
  # Perspective vertical deviation around median ring projection, limited to
  # a few pixels; manually selected source rows align construction bands.
  y0=yy[:,None]+np.clip(uv[...,1]-np.median(uv[...,1],axis=1)[:,None],-2*s,2*s)
  direction=O-P;direction/=np.linalg.norm(direction,axis=-1,keepdims=True);inc=np.sum(direction*N,axis=-1)
  valid=(inc>.18)&(Y[:,None]>h0+1.8)&(Y[:,None]<ht-2.0)&(u>.035)&(u<.965)&(u0>=1)&(u0<ww-2)&(y0>=1)&(y0<hh-2)
  col=cv2.remap(im,u0.astype('f4'),y0.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  # Excessively saturated foreground greenery or blank blue sky rejected.
  valid&=~((col[...,1]>col[...,0]+.13)&(col[...,1]>col[...,2]+.10))
  valid&=~((col[...,2]>col[...,0]+.20)&(col[...,2]>col[...,1]+.08))
  source.append(col);masks.append(valid);weights.append(np.maximum(inc,0)**3*valid)
 c=np.array(source,'f4');m=np.array(masks);w=np.array(weights,'f4')
 # Fixed source-facing weighted medoid, with corroboration by another
 # independent calibrated image. Exposure variation less on same sequence.
 summed=w.sum(0);avg=(c*w[...,None]).sum(0)/np.maximum(summed[...,None],1e-7);dist=np.abs(c-avg).mean(-1);eligible=m&(dist<.19);w*=eligible;cnt=eligible.sum(0);ok=(cnt>=2)&(w.sum(0)>1e-5);ok=minimum_filter(ok.astype('u1'),size=3)>0
 # Retain highest-weighted source detail, avoid cross-view blur, but slight
 # blending where colors consistent. Unsupported backside remains physical.
 best=w.argmax(0);single=np.take_along_axis(c,best[None,...,None],axis=0)[0];mix=(c*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-6);rgb=np.where(ok[...,None],.75*single+.25*mix,0);I=np.uint8(np.clip(np.concatenate([rgb,ok[...,None]],-1)*255,0,255));Image.fromarray(I).save(out/(mode+'-rgba.png'))
 return {'mode':mode,'sourceCount':len(queries),'twoViewSupportedTexels':int(ok.sum()),'fullAtlasCoverage':float(ok.mean()),'visibleUpperCoverage':float(ok[(Y[:,None]>h0+1.8).repeat(W,1)].mean())}
results=[pack('dusk',qd,dObs),pack('day',qst,sObs)]
(out/'atlas-1233-public.json').write_text(json.dumps({'profile':'site-contained 1231 fixed construction stage','textureSize':[W,H],'rows':results,'profileY':levels.tolist(),'profileRadii':radii.tolist(),'limits':'Rectified source radiance, source-facing and corroboration. Effective native resolution less than atlas; partial upper body and covered sides only, base/hidden sides modeled, night inferred. No whole-photo holdout colors.'},indent=2));print(results,flush=True)
proof=Image.new('RGB',(1024,550),'#222');dr=ImageDraw.Draw(proof)
for i,mode in enumerate(['day','dusk']):
 im=Image.open(out/(mode+'-rgba.png')).convert('RGBA');im.thumbnail((500,500));bg=Image.new('RGBA',im.size,'#242424');bg.alpha_composite(im);proof.paste(bg.convert('RGB'),(i*512,0));dr.text((i*512+5,512),mode+' | source-supported construction stage',fill='white')
proof.save(out/'atlas-1233-proof-private.jpg',quality=93)
