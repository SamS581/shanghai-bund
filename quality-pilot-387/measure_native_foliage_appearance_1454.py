"""Native source foliage appearance audit at measured approximate range:
small camera-tangent patches around actual stereo vegetation points.
Metric angular scales are approximate because foliage is nonplanar.
Separate low planted border from canopy; training camera split, no whole
appearance holdout. Aggregate chroma and feature scale, not plant ID,
exact individual leaf sizes or reconstructed albedo.
"""
import json,numpy as np,cv2,os
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'route-native-canopy-1410';fg=os.getenv('BUND_FOLIAGE_FOREGROUND','0')=='1';o=d/'native-appearance-1454'/('foreground' if fg else '.');o.mkdir(parents=True,exist_ok=True);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rng=np.random.default_rng(1454);cv2.setNumThreads(1);N=72;step=.005;u0,v0=np.meshgrid((np.arange(N,dtype='f4')-(N-1)/2)*step,(np.arange(N,dtype='f4')-(N-1)/2)*step);rows=[];patches={'border':[],'canopy':[]}
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def proj(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5).astype('f4')
def spec(Y):
 f=[Y]+[cv2.GaussianBlur(Y,(0,0),s/step,borderType=cv2.BORDER_REFLECT)for s in [.0075,.02,.05]]
 return [float(np.std((f[i]-f[i+1])[8:-8,8:-8]))for i in range(3)]
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM'],'f4');R=np.asarray(q['rotationCameraToWorld'],'f4');sid=q['id'];D=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=D['shape'];vi,ui=np.divmod(D['index'],dw);lon=(ui+.5)/dw*2*np.pi;lat=(.5-(vi+.5)/dh)*np.pi;lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape;L=lab[np.clip(((vi+.5)/dh*h).astype(int),0,h-1),np.clip(((ui+.5)/dw*w).astype(int),0,w-1)];sel=(L==8)&(D['depth']>2.3)&(D['depth']<10)&(D['agree']>=2)
 if sel.sum()<8:continue
 rays=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1)[sel];dep=D['depth'][sel];P=(rays@R.T)*dep[:,None]+C;ht=P[:,1]-gy(P[:,0],P[:,2]);margin=np.interp(P[:,2],E[:,0],E[:,1]+E[:,2])-P[:,0];I=cv2.imread(str(Path('native-route-train')/(sid+'.jpg')));dy=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1'))
 for cls in ('border','canopy'):
  ok=(margin>.3)&(margin<15)&((ht>.35)&(ht<2.4) if cls=='border' else (ht>2.4)&(ht<12));ix=np.flatnonzero(ok);rng.shuffle(ix);stats=[];loc=[]
  for j in ix[:120]:
   if len(loc)>0 and min(np.linalg.norm(P[j]-v)for v in loc)<.32:continue
   ray=rays[j];look=np.cross(ray,[0,1,0]);look/=max(np.linalg.norm(look),1e-6);up=np.cross(look,ray);r=ray*dep[j]+u0[...,None]*look+v0[...,None]*up;u,v=proj(r,w,h);L0=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);B=cv2.remap(dy,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
   if (L0==8).mean()<.98 or B.any():continue
   u,v=proj(r,I.shape[1],I.shape[0]);im=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1];rgb=im.astype('f4')/255;Y=rgb@np.array([.2126,.7152,.0722],'f4')
   if np.median(Y)<.035 or np.median(Y)>.77 or (Y>.95).mean()>.02:continue
   # Native high-resolution material-only gate excludes obvious bright
   # backdrop through canopy holes even if coarse semantic vegetation
   # label labels it. Preserve dark olive/red tones, but avoid treating
   # white windows/sky as leaf texture. Separate from mixed silhouette.
   neutral=(rgb.max(-1)-rgb.min(-1))<.07;bright=(Y>max(.22,2.8*float(np.median(Y))))&neutral
   if fg and (bright.mean()>.025 or np.quantile(Y,.98)>.45):continue
   log=np.log(np.maximum(np.where(Y<.04045,Y/12.92,((Y+.055)/1.055)**2.4),.004));med=np.median(rgb.reshape(-1,3),axis=0);chroma=np.median((rgb[...,1]-rgb[...,0])/(np.maximum(rgb.sum(-1),.04)));spec0=spec(log);stats.append([*med,float(chroma),*spec0]);loc.append(P[j]);
   if i%4!=1 and len(patches[cls])<64:patches[cls].append(im)
   if len(stats)>=10:break
  if stats:
   tile=next((t['tile']for t in G['tiles']if t['boundsXZ'][1]<=C[2]<t['boundsXZ'][3]),'outside');rows.append({'cameraOrdinal':i,'tile':tile,'role':'reserve' if i%4==1 else 'fit','heightClass':cls,'patchCount':len(stats),'medianStats':np.median(stats,axis=0).tolist()})
 if i%24==0:print('1454',i,sum(q['patchCount'] for q in rows),flush=True)
stats={}
for cls in ('border','canopy'):
 rec={}
 for role in ('fit','reserve'):
  r=[q for q in rows if q['heightClass']==cls and q['role']==role]
  if not r:continue
  a=np.array([q['medianStats'] for q in r]);m=np.median(a,axis=0);rec[role]={'cameraCount':len(r),'patchCount':sum(q['patchCount']for q in r),'medianSRGB':m[:3].tolist(),'medianGreenRedChroma':float(m[3]),'medianRelativeLogBandRMS':m[4:].tolist(),'cameraBalancedP10':np.quantile(a,.1,axis=0).tolist(),'cameraBalancedP90':np.quantile(a,.9,axis=0).tolist()}
 stats[cls]=rec
rep={'conservativeForegroundGate':fg,'patchSizeM':N*step,'angularMetricSampleM':step,'uniqueCameras':len({q['cameraOrdinal']for q in rows}),'classStats':stats,'limits':'Actual native source foliage camera-tangent patches at stereo range, approximate metric scale because foliage nonplanar. Semantic vegetation only, dynamic person labels excluded. Conservative foreground chroma/brightness gate excludes obvious bright neutral background holes; relative source radiance/chroma/texture, no exact leaf identity/species, true surface BRDF or absolute albedo. Whole-photo appearance reserves excluded.'};(o/'native-appearance-1454-public.json').write_text(json.dumps(rep,indent=2));(o/'camera-aggregate-1454-private.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(o/'sample-appearance-patches-1454-private.npz',**{k:np.asarray(v,'u1')for k,v in patches.items()})
im=Image.new('RGB',(864,410),'#222');g=ImageDraw.Draw(im)
for i,cls in enumerate(('border','canopy')):
 g.text((8,i*205+4),cls+' | native source green patches at approximate .36 m local angular width',fill='white')
 for j,a in enumerate(patches[cls][:12]):im.paste(Image.fromarray(a).resize((72,72)),((j%12)*72,i*205+28))
 for j,a in enumerate(patches[cls][12:24]):im.paste(Image.fromarray(a).resize((72,72)),((j%12)*72,i*205+100))
 g.text((8,i*205+178),f"Independent source classes: {stats[cls].get('fit',{}).get('cameraCount',0)} fit | {stats[cls].get('reserve',{}).get('cameraCount',0)} reserve cameras",fill='white')
im.save(o/'native-appearance-1454-private.jpg',quality=93);print(rep,flush=True)
