"""Native dusk radiance for already calibrated solid Bank of China and
Peace Hotel roof planes. Use only frozen training panoramas, semantic
building gate and source-depth occlusion check. Choose one corroborated native source per face; avoid patchy per-texel view switching.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,minimum_filter,gaussian_filter
p=Path('quality-pilot-387');d=p/'north-dusk-830';d.mkdir(exist_ok=True);A=json.load(open(p/'north-night-583/bake-report-private.json'))
tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
poses=[]
for z in [-201,-190,-178,-164,-150,-133,-115,-96]:
 q=min(tr,key=lambda q:abs(q['cameraLocalM'][2]-z))
 if q['id'] not in [v['id'] for v in poses]:poses.append(q)
# Actual source originals, decode one by one and use native colors at
# bounded atlas resolution; no external image generation.
def build(k,q):
 if k.startswith('bank'):
  t=np.array(q['axisWorld']);n=np.array(q['normalWorld']);u0,u1=q['uBounds'];v0,v1=q['vBounds'];origin=np.array(q['originWorldM'])
  W,H=round((u1-u0)*28),round((v1-v0)*28);U,V=np.meshgrid(np.linspace(u0,u1,W),np.linspace(v1,v0,H));X=origin+U[:,:,None]*t+V[:,:,None]*[0,1,0];domain=np.ones((H,W),bool)
 else:
  a,b,c=[np.array(q[v]) for v in ('southCorner','northCorner','peak')];u=b-a;v=c-(a+b)/2;n=np.cross(u,v);n/=np.linalg.norm(n)
  if (k=='peaceEast' and n[0]<0) or (k=='peaceSouth' and n[2]<0):n=-n
  W,H=460,560;U,V=np.meshgrid(np.linspace(0,1,W),np.linspace(1,0,H));X=a+U[:,:,None]*u+V[:,:,None]*v;domain=(U>=V*.5)&(U<=1-V*.5)
 return X,n,domain
work={k:{'X':build(k,A[k])[0].astype('f4'),'n':build(k,A[k])[1],'domain':build(k,A[k])[2],'rgb':[],'weights':[]} for k in ('bankEast','bankSouth','peaceEast','peaceSouth')}
for i,q in enumerate(poses):
 id=q['id'];C=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld'])
 im=Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB');im.thumbnail((4800,2400));im=np.array(im);H,W=im.shape[:2]
 L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));B=minimum_filter((L==2).astype('u1'),size=3,mode='nearest')
 z=np.load(Path('capture/depth')/(id+'.npz'));h,w=z['shape'];D=np.full(h*w,np.inf,'f4');D[z['index']]=z['depth'];D=minimum_filter(D.reshape(h,w),size=3,mode='nearest')
 for k,a in work.items():
  X=a['X'];R0=X-C;Y=R0@R;dist=np.linalg.norm(Y,axis=-1);u=np.mod(np.arctan2(Y[...,0],-Y[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(Y[...,1]/np.maximum(dist,1e-3),-1,1))/np.pi
  cos=(-R0*a['n']).sum(-1)/np.maximum(dist,1e-3);lab=B[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]>0;dep=D[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w]
  gate=a['domain']&lab&(cos>.12)&(dist<180)&(~np.isfinite(dep)|(dep>dist-7.))
  coords=[np.clip(v*H-.5,0,H-1),(u*W-.5)%W];color=np.stack([map_coordinates(im[:,:,j],coords,order=1,mode='wrap') for j in range(3)],-1).astype('u1')
  wgt=np.where(gate,(np.maximum(cos,0)**1.5)/np.maximum(dist,1),0).astype('f4');a['rgb'].append(color);a['weights'].append(wgt)
 print('829 source',i,flush=True)
rows={}
for k,a in work.items():
 C=np.stack(a['rgb']);W=np.stack(a['weights']);M=W>0;count=M.sum(0);RGB=C.astype('f4')/255.;R=np.where(M[...,None],RGB,np.nan)
 with np.errstate(all='ignore'):med=np.nanmedian(R,axis=0)
 D=np.mean(np.abs(RGB-med[None]),axis=-1);agree=M&(D<.11);support=agree.sum(0)
 # Prefer sharp high-facing source closest to median. Avoid color averaging
 # of misaligned windows; choose an actual source texel.
 score=np.where(agree,W*np.exp(-np.nan_to_num(D,nan=100.)/.055),0.);best=int(np.argmax(score.reshape(len(poses),-1).sum(1)));rgb=C[best]
 alpha=((support>=2)&M[best]&(np.nan_to_num(D[best],nan=100.)<.16)).astype('f4')*np.clip((support-1)/2,0,1);alpha=gaussian_filter(alpha,1.10)*a['domain'];rgba=np.dstack([rgb,np.uint8(alpha*255)]);Image.fromarray(rgba).save(d/(k+'-rgba.png'))
 q=dict(A[k]);q['texture']=str(d/(k+'-rgba.png'));q['chosenTrainingSource']=poses[best]['id'];q['actualSelectedAlphaPixels']=int((alpha>.05).sum());q['eligibleTexels']=int(a['domain'].sum());q['corroboratedTexels']=int((support>=2).sum());q['medianAgreeingSources']=float(np.median(support[support>=2])) if (support>=2).any() else 0;q['size']=[int(rgb.shape[1]),int(rgb.shape[0])];rows[k]=q
 print(k,q['corroboratedTexels'],q['eligibleTexels'],flush=True)
rep={'source':'Mapillary native-route training CC BY-SA 4.0 (previous authorized survey); eight frozen train cameras, no holdouts or owner images.','trainingCameraCount':len(poses),'faces':rows,'limits':'Existing measured approximate planes; one native source per face, corroborated colors with semantic and coarse depth gates. Not actual surface geometry and no claim of exact texture accuracy. Must compare new whole-photo and walking views.'}
(d/'bake-830-private.json').write_text(json.dumps(rep,indent=2));(d/'bake-830-public.json').write_text(json.dumps({'trainingCameraCount':len(poses),'faces':{k:{a:q[a] for a in ['eligibleTexels','corroboratedTexels','actualSelectedAlphaPixels','medianAgreeingSources','size']} for k,q in rows.items()},'source':rep['source'],'limits':rep['limits']},indent=2))
