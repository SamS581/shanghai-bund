"""Train-only native route persistent medium-scale stone detail. Work in
mode-independent relative luminance; reject moving shadows and people via
multiple independent source agreement and reserved TRAIN-role camera
validation. Remove measured broad stone band edges and narrow grout,
not a direct photograph or a recovered absolute reflectance."""
from pathlib import Path
import json,numpy as np,cv2,warnings
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'route-native-joints-1399/relative-stone-1488';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);T0={q['tile']:q for q in json.load(open(p/'route-native-joints-1399/fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(p/'route-native-joints-1399/stripe-1402/route-stripes-1402-public.json'))['tiles']};cv2.setNumThreads(1);step=.02
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(ray,w,h):
 n=np.linalg.norm(ray,axis=-1);return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
results=[];proof=Image.new('RGB',(4*300,4*380),'#25282c');dr=ImageDraw.Draw(proof)
for ti,t in enumerate(G['tiles']):
 tile=t['tile'];
 if tile not in ('tile-00','tile-04','tile-09','tile-12'):continue
 _,z0,_,z1=t['boundsXZ'];cs=np.interp(np.linspace(z0,z1,100),E[:,0],E[:,1]);x0=float(np.floor((cs.min()-5.3)/step)*step);x1=float(np.ceil((cs.max()+5.3)/step)*step);W=int(round((x1-x0)/step));H=int(round((z1-z0)/step));X,Z=np.meshgrid(x0+(np.arange(W,dtype='f4')+.5)*step,z0+(np.arange(H,dtype='f4')+.5)*step);P=np.stack([X,gy(X,Z),Z],-1).astype('f4');cx=np.interp(Z,E[:,0],E[:,1]);lo=cx+np.interp(Z,E[:,0],E[:,2]);hi=cx+np.interp(Z,E[:,0],E[:,3]);corr=(X>=lo-1.1)&(X<=hi+1.1)
 # Preserve real broad stripe edges in the physical shader, not a second
 # baked darkness band. Use fixed train geometry only; rejected stripe
 # tiles omit the modulation instead of claiming reflectance.
 b=B.get(tile);geom=T0.get(tile)
 if not b or not b['qualifiedBandCandidate'] or not geom or not geom['qualifiedOrientation']:results.append({'tile':tile,'qualifiedRelativeVariation':False,'reason':'stripe geometry insufficient'});continue
 theta=b['directionRadians'];V=-np.sin(theta)*X+np.cos(theta)*Z;U=np.cos(theta)*X+np.sin(theta)*Z;interior=corr.copy()
 for v in b['bands']:
  dist=abs(abs(V-v['centerVM'])-v['widthM']*.5);interior&=dist>.25
 # Only exclude grout location if fixed phase actually qualified.
 for a,C in zip(geom['axes'],[U,V]):
  if a.get('qualifiedWorldGrid'):interior&=abs((C/a['pitchM']-a['phase']+.5)%1-.5)*a['pitchM']>.06
 cams=[q for q in Q if z0-9<=q['cameraLocalM'][2]<=z1+9]
 if len(cams)<5:continue
 # Reserve every third training-role camera in this local camera set
 # before estimation. Whole appearance holdouts never accessed.
 test={q['id'] for i,q in enumerate(cams) if i%3==1};S=[];known=[]
 for q in cams:
  id=q['id'];C=np.array(q['cameraLocalM'],'f4');D=P-C;dist=np.linalg.norm(D,axis=-1);inc=np.maximum(0,-D[...,1]/np.maximum(dist,1e-6));ray=D@np.array(q['rotationCameraToWorld'],'f4');L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));u,v=project(ray,L.shape[1],L.shape[0]);lab=cv2.remap(L,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(cv2.dilate(np.uint8((L>=11)&(L<=18)),np.ones((9,9),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);im=cv2.imread(str(Path('native-route-train')/(id+'.jpg')));u,v=project(ray,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);srgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY).astype('f4')/255;Y=np.where(srgb<.04045,srgb/12.92,((srgb+.055)/1.055)**2.4);log=np.log(np.maximum(Y,.018))
  ok=np.isin(lab,[0,1])&(dyn==0)&corr&(dist<8.5)&(inc>.36)&(srgb>.13)&(srgb<.83);ok=cv2.erode(ok.astype('u1'),np.ones((7,7),'u1'))>0
  if ok.sum()<2500:continue
  # Smooth away sub-centimeter joints and remove larger gradients.
  sm=cv2.GaussianBlur(ok.astype('f4'),(0,0),.022/step);small=cv2.GaussianBlur(log*ok,(0,0),.022/step)/np.maximum(sm,1e-6);bg=cv2.GaussianBlur(ok.astype('f4'),(0,0),.14/step);large=cv2.GaussianBlur(log*ok,(0,0),.14/step)/np.maximum(bg,1e-6);valid=ok&interior&(sm>.92)&(bg>.92);v=np.clip(small-large,-.22,.22);S.append(np.where(valid,v,np.nan).astype('f4'));known.append({'id':id,'z':float(C[2]),'reserve':id in test,'samples':int(valid.sum())})
 if len(S)<5:continue
 S=np.array(S);train=np.array([not x['reserve'] for x in known]);reserve=~train
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(S[train],axis=0);mad=np.nanmedian(abs(S[train]-med),axis=0)
 med=np.nan_to_num(med);mad=np.nan_to_num(mad,nan=1.);n=np.isfinite(S[train]).sum(0);agree=np.isfinite(S[train])&(abs(S[train]-med)<.065);n2=agree.sum(0);sign=(np.sign(S[train])==np.sign(med))&agree;strong=(abs(med)>.022);ok=(n>=3)&(n2>=3)&(mad<.045)&((sign.sum(0)>=3)|~strong)&interior
 # Actual lighting-independent candidate amplitude: bounded coarse
 # variation, not new diffuse base color. Neutral where unsupported.
 gain=np.clip(np.exp(med),.82,1.20);gain[~ok]=1.
 metrics=[]
 for v,k in zip(S[reserve],[x for x in known if x['reserve']]):
  m=ok&np.isfinite(v)
  if m.sum()<250:continue
  a=float(abs(v[m]).mean());b1=float(abs(v[m]-med[m]).mean());metrics.append({'id':k['id'],'stationM':k['z'],'observedPixels':int(m.sum()),'flatRelativeMAE':a,'candidateRelativeMAE':b1,'relativeImprovementPct':100*(1-b1/max(a,1e-8))})
 wins=sum(q['relativeImprovementPct']>0 for q in metrics);avg=float(np.mean([q['relativeImprovementPct'] for q in metrics])) if metrics else None;qual=bool(len(metrics)>=2 and wins>=max(2,int(np.ceil(.67*len(metrics)))) and avg>4. and (ok&strong).sum()*step*step>1.)
 row={'tile':tile,'boundsXZ':[x0,z0,x0+W*step,z0+H*step],'texelM':step,'trainingCameras':int(train.sum()),'geometryReservedCameras':int(reserve.sum()),'persistentSupportM2':float(ok.sum()*step*step),'strongVariationM2':float((ok&strong).sum()*step*step),'meanReservedImprovementPct':avg,'reservedWins':wins,'validReservedComparisons':len(metrics),'qualifiedRelativeVariation':qual,'metrics':metrics};results.append(row);print(row,flush=True)
 alpha=np.uint8(np.clip(cv2.distanceTransform(ok.astype('u1'),cv2.DIST_L2,3)/3,0,1)*255);data=np.uint8(np.clip(gain*.5*255,0,255)+.5);I=np.dstack([data,data,data,alpha]);Image.fromarray(I).save(o/(tile+'-relative-private.png'))
 rect=Image.fromarray(np.uint8(np.clip((gain-1)*2+.5,0,1)*255));rect.thumbnail((300,350));xx=ti%4*300;yy=ti//4*380;proof.paste(rect,(xx,yy));dr.text((xx+3,yy+355),tile+(' qualified' if qual else ' rejected'),fill='white')
rep={'tiles':results,'qualifiedTiles':sum(q['qualifiedRelativeVariation'] for q in results),'qualifiedSupportM2':sum(q.get('persistentSupportM2',0) for q in results if q['qualifiedRelativeVariation']),'sourceStrongVariationM2':sum(q.get('strongVariationM2',0) for q in results if q['qualifiedRelativeVariation']),'candidateFineBandSigmaM':[.022,.14],'limits':'Direct native source per-camera relative band-pass luminance, persistent cross-camera texture support, separate source geometry reserves. Approximate illumination separation; no direct color/albedo, no appearance-reserve render or final candidate selection.'};(o/'relative-stone-1488-public.json').write_text(json.dumps(rep,indent=2));proof.save(o/'relative-proof-1488-private.jpg',quality=94);print({k:v for k,v in rep.items() if k!='tiles'},flush=True)
