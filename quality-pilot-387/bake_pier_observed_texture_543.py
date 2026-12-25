"""Native photo baking on existing local pier quads.
Train-only projection, semantic/dense stereo gating, color consensus.
Unsupported texels remain transparent; no filling from holdouts or people.
Private maps and calibrated observations stay private.
"""
from pathlib import Path
import json, numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387');out=p/'pier-texture-543';out.mkdir(exist_ok=True)
poses=[x for x in json.load(open('capture/poses.json'))['poses'] if x['role']=='train'];faces=json.load(open(p/'pier-surface-faces-543-private.json'))
jobs={q['id']:[] for q in poses};maps=[]
for idx,a in enumerate(faces):
 V=np.array(a['world']);N=np.array(a['normal']);C=V.mean(0)
 # Quads ordered by existing mesh loop; grid follows loop winding.
 w,h=[max(24,min(192,int(np.ceil(np.linalg.norm(V[j]-V[0])*100)))) for j in (1,3)]
 U,T=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
 P=(1-T[...,None])*((1-U[...,None])*V[0]+U[...,None]*V[1])+T[...,None]*((1-U[...,None])*V[3]+U[...,None]*V[2])
 # Prefer visible oblique to extreme grazing.
 cand=[]
 for q in poses:
  d=np.array(q['cameraLocalM'])-C;dist=np.linalg.norm(d);cos=N@d/max(dist,1e-8)
  if dist<15 and cos>.25:cand.append((cos/dist**2,q))
 cand=sorted(cand,key=lambda x:-x[0])[:8]
 maps.append(dict(P=P,obs=[],size=(w,h),metadata=a))
 for weight,q in cand:jobs[q['id']].append((idx,weight))
def uv(r,shape):
 H,W=shape;norm=np.linalg.norm(r,axis=-1);u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*W/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(r[...,1]/norm,-1,1))/np.pi)*H-.5
 return u,v,norm
def index(u,v,shape):
 H,W=shape;return np.clip(np.rint(v).astype(int),0,H-1),np.rint(u).astype(int)%W
def bilinear(I,u,v):
 H,W=I.shape[:2];x=np.floor(u).astype(int);y=np.clip(np.floor(v).astype(int),0,H-1);du=u-np.floor(u);dv=np.clip(v-y,0,1)
 return ((1-dv)[...,None]*((1-du)[...,None]*I[y,x%W]+du[...,None]*I[y,(x+1)%W])+dv[...,None]*((1-du)[...,None]*I[np.minimum(y+1,H-1),x%W]+du[...,None]*I[np.minimum(y+1,H-1),(x+1)%W])).astype('f4')
for i,q in enumerate(poses):
 id=q['id']
 if not jobs[id]:continue
 I=np.array(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')))
 D=np.load(Path('capture/depth')/(id+'.npz'));H,W=D['shape'];d=np.zeros(H*W,'f4');supported=D['agree']>=2;d[D['index'][supported]]=D['depth'][supported];d=d.reshape(H,W)
 dd,inds=distance_transform_edt(d==0,return_indices=True);approx=d[tuple(inds)]
 cam=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld'])
 for idx,w in jobs[id]:
  m=maps[idx];r=(m['P']-cam)@R
  u,v,dist=uv(r,I.shape[:2]);rgb=bilinear(I,u,v)
  lu,lv,_=uv(r,L.shape);lab=L[index(lu,lv,L.shape)]
  du,dv,_=uv(r,d.shape);di=index(du,dv,d.shape)
  # Constrained to surfaces with depth corroboration and no temporary objects.
  depth_ok=(dd[di]<=3)&(abs(approx[di]-dist)<np.maximum(.20,dist*.035))
  mask=depth_ok&np.isin(lab,[1,2,3,4])
  m['obs'].append((rgb,mask,w,id))
 if i%15==0:print('processed camera',i,flush=True)
rows=[]
for idx,m in enumerate(maps):
 if len(m['obs'])<2:continue
 a=np.stack([q[0] for q in m['obs']]);valid=np.stack([q[1] for q in m['obs']]);w=np.array([q[2] for q in m['obs']])[:,None,None]
 # compute median only where measured static support exists.
 with np.errstate(invalid='ignore'):
  import warnings
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(np.where(valid[...,None],a,np.nan),axis=0)
 agree=valid&(np.mean(abs(a-med),axis=-1)<25)
 weight=agree*w;count=agree.sum(0);support=count>=2
 fused=(a*weight[...,None]).sum(0)/np.maximum(weight.sum(0)[...,None],1e-8)
 coverage=float(support.mean())
 if coverage<.08:continue
 im=np.zeros((*support.shape,4),np.uint8);im[:,:,:3]=np.uint8(np.clip(fused,0,255));im[:,:,3]=np.uint8(support*255)
 name=f'face-{idx:03d}.png';Image.fromarray(im).save(out/name)
 rows.append(dict(index=idx,object=m['metadata']['object'],face=m['metadata']['face'],coverage=coverage,areaM2=m['metadata']['area'],supportedM2=m['metadata']['area']*coverage,sourceCount=len(m['obs']),supportedTexels=int(support.sum()),file=name,size=m['size'],sourceStatus=m['metadata']['sourceStatus']))
rows.sort(key=lambda x:-x['coverage'])
rep={'candidateFaces':len(maps),'facesWithMin8PctCoverage':len(rows),'supportedM2':sum(x['supportedM2'] for x in rows),'supportedTexels':sum(x['supportedTexels'] for x in rows),'supportAtLeast2TrainingImages':True,'limits':'Approximate existing geometry; native photograph color, not true isolated albedo; only static labels plus depth-consistent samples. Reject any textures with misplaced geometry after visual review. Whole-photo holdouts excluded.','faces':rows}
(out/'report-private.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='faces'},flush=True)
n=min(48,len(rows));contact=Image.new('RGB',(6*200,max(1,(n+5)//6)*160),(35,35,35));dr=ImageDraw.Draw(contact)
for i,r in enumerate(rows[:n]):
 im=Image.open(out/r['file']).convert('RGBA');im.thumbnail((194,130));x=(i%6)*200;y=i//6*160;contact.paste(im,(x,y+27),im);dr.text((x+5,y+5),f"{r['index']} {r['coverage']:.0%}",fill='white')
contact.save(out/'training-contact-private.jpg',quality=92)
