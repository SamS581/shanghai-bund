"""Direct projected original-day stone strip measurements using improved
near camera poses and physical ground. Camera-level fitting/reserve split.
Classify dark vs light from each original's observed radiance curve, not
from a blurred multi-view atlas. Fixed slab orientation from 1382, no new
appearance reserve source fit."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter1d,label
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349';o=d/'native-joints-1381/rectangle-fit-1382';J=json.load(open(o/'phase-poses-1384-private.json'))['poses'];Q=json.load(open(o/'rectangular-joints-1382-public.json'));G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];theta=Q['orientationRadians'];cv2.setNumThreads(1)
keys=sorted({r['name'] for r in Q['rows']});train={r['name'] for r in Q['rows'] if r['role']=='fit'}
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
step=.035;x0,z0,x1,z1=8.5,105,31,127.;X,Z=np.meshgrid(np.arange(x0+step/2,x1,step),np.arange(z0+step/2,z1,step));P=np.stack([X,gy(X,Z),Z],-1);W0=z1-z0;U=X*np.cos(theta)+Z*np.sin(theta);V=-X*np.sin(theta)+Z*np.cos(theta)
rows=[];maps=[];masks=[];vals=[];proof=Image.new('RGB',(3*460,3*480),'#222');dr=ImageDraw.Draw(proof)
for i,key in enumerate(keys):
 q=J[key];im=cv2.imread(str(d/'images'/key));m=cv2.imread(str(d/'ground-masks-1356'/(key+'.png')),0);h,w=m.shape;Xc=(P-np.array(q['C']))@np.array(q['R']).T;zz=Xc[...,2];uv=Xc[...,:2]/np.maximum(zz[...,None],.05);r=(uv*uv).sum(-1);k1,k2=q['radial'];uv*=1+k1*r[...,None]+k2*r[...,None]**2;fx,fy,cx,cy=np.array(q['Knormalized'])*[w,h,w,h];u=(uv[...,0]*fx+cx-.5).astype('f4');v=(uv[...,1]*fy+cy-.5).astype('f4');c=cv2.remap(im,u,v,cv2.INTER_LINEAR)[...,::-1].astype('f4')/255;mask=cv2.remap(m,u,v,cv2.INTER_NEAREST)>0
 gray=c@np.array([.2126,.7152,.0722]);duz,dux=np.gradient(u);dvz,dvx=np.gradient(v);tr=dux**2+duz**2+dvz**2+dvx**2;det=(dux*dvz-duz*dvx)**2;smin=np.sqrt(np.maximum((tr-np.sqrt(np.maximum(tr*tr-4*det,0)))/2,0));ok=mask&(zz>1.8)&(zz<14)&(smin>.45)&(gray>.19)&(gray<.67)&(c.max(-1)-c.min(-1)<.17);ok=cv2.erode(ok.astype('u1'),np.ones((5,5),'u1'))>0
 # Stable two-class threshold with source mode separation, use training
 # photo only. Reserve photos undergo identical classification for fixed
 # evaluation, never contribute to stripe direction or center fitting.
 val=gray[ok];assert len(val)>500
 L=float(np.quantile(val,.72));D=float(np.quantile(val,.15));mid=(L+D)/2;score=np.clip((L-gray)/max(L-D,.055),0,1);maps.append(score);masks.append(ok);vals.append(gray)
 rows.append({'name':key,'role':'fit' if key in train else 'geometry-reserve','samples':int(ok.sum()),'lightQuantile':L,'darkQuantile':D,'contrast':L-D});print(rows[-1],flush=True)
 imc=np.uint8(np.clip(c,0,1)*255);imc[~ok]=0;ii=Image.fromarray(imc);ii.thumbnail((460,450));a=i%3*460;b=i//3*480;proof.paste(ii,(a,b));dr.text((a+4,b+453),key+' '+rows[-1]['role'],fill='white')
maps=np.asarray(maps);masks=np.asarray(masks);vals=np.asarray(vals);T=np.array([i for i,key in enumerate(keys) if key in train]);R=np.array([i for i,key in enumerate(keys) if key not in train]);V0=V.min()-.03;bs=.06;nb=int((V.max()-V0)/bs)+2;ind=np.clip(((V-V0)/bs).astype('i4'),0,nb-1);vv=V0+(np.arange(nb)+.5)*bs
# Per-camera normalized profiles: equal vote per camera when it observes
# a bin densely, preventing far views from dominating the fitted stripes.
prof=[];cover=[]
for i in range(len(keys)):
 ok=masks[i];n=np.bincount(ind[ok],minlength=nb);s=np.bincount(ind[ok],weights=maps[i][ok],minlength=nb);prof.append(gaussian_filter1d(s,.8)/np.maximum(gaussian_filter1d(n.astype(float),.8),1));cover.append(n)
prof=np.asarray(prof);cover=np.asarray(cover);good=cover[T]>35;mean=(prof[T]*good).sum(0)/np.maximum(good.sum(0),1);nc=good.sum(0);sel=(mean>.60)&(nc>=2);labels,n=label(sel);bands=[]
for j in range(1,n+1):
 v=vv[labels==j];width=v.max()-v.min()+bs;center=(v.max()+v.min())/2
 if .24<width<2.6:bands.append({'centerVM':float(center),'widthM':float(width),'fitMeanDarkScore':float(mean[labels==j].mean()),'fitViewCount':int(np.median(nc[labels==j]))})
assert len(bands)>0
prior=next(z for z in json.load(open(p/'paving-patterns.json'))['tiles'] if z['tile']=='tile-08');before=abs(((Z-prior['slopeDzDx']*X)/prior['pitchM']-prior['phaseCenter']+.5)%1-.5)<prior['bandWidthFraction']*.5
old=json.load(open(p/'public-day-ground-1146/native-anchor-1149/stripe-1150-public.json'));oldMask=np.zeros_like(before)
for b in old['bands']:
 if b['qualified']:oldMask|=abs(Z-old['selectedSlopeDzDx']*X-b['centerPhaseZMinusSlopeXM'])<b['widthM']/2
new=np.zeros_like(before)
for b in bands:new|=abs(V-b['centerVM'])<b['widthM']/2
# Fit whole physical slab rows with fixed 1382 grid, not a hand-tuned width.
# Camera-level votes on observed dark classification with support.
pitch=float(Q['axes'][1]['pitchM']);phase=float(Q['axes'][1]['phase']);cell=np.floor(V/pitch-phase).astype('i4');cells=[];full=np.zeros_like(new)
for k in range(int(cell.min()),int(cell.max())+1):
 vote=[]
 for i in T:
  m=masks[i]&(cell==k)
  if m.sum()>150:vote.append(float((maps[i,m]>.60).mean()))
 if len(vote)<2:continue
 q=float(np.mean(vote));entry={'index':k,'startVM':float((k+phase)*pitch),'endVM':float((k+1+phase)*pitch),'trainDarkFraction':q,'cameraVotes':len(vote),'selectedDark':q>.50};cells.append(entry)
 if entry['selectedDark']:full|=cell==k
metrics=[]
for i in R:
 ok=masks[i]
 def measure(m):
  a=ok&m;b=ok&~m
  if a.sum()<100 or b.sum()<100:return None
  truth=maps[i]>.60;tp=int((ok&m&truth).sum());fp=int((ok&m&~truth).sum());fn=int((ok&~m&truth).sum());return {'predictedDarkPixels':int(a.sum()),'predictedLightPixels':int(b.sum()),'observedLumaContrast':float(vals[i,b].mean()-vals[i,a].mean()),'darkClassificationScore':float((maps[i,a].mean()+1-maps[i,b].mean())/2),'darkIoU':float(tp/max(1,tp+fp+fn)),'darkF1':float(2*tp/max(1,2*tp+fp+fn))}
 metrics.append({'name':keys[i],'priorPeriodic':measure(before),'prior2026Nonperiodic':measure(oldMask),'newDirectNative':measure(new),'physicalSlabRows':measure(full)})
print(bands,metrics,flush=True)
proof.save(o/'native-stripe-1389-private.jpg',quality=93);rep={'fitCameras':len(T),'geometryReservedCameras':len(R),'orientationRadians':theta,'normalAxis':'V=-sin(theta)*X+cos(theta)*Z','boundsXZ':[x0,z0,x1,z1],'bands':bands,'physicalSlabRows':cells,'rows':rows,'cameraReserveMetrics':metrics,'limits':'Actual geometry-calibrated daytime source orthorectification, separate per-camera dark score. No appearance reserve fit, no exact ground material albedo or final placement claim. Fixed previous stripe candidates compared without refitting.'};(o/'native-stripe-1389-public.json').write_text(json.dumps(rep,indent=2))
