"""Project actual training-only static pavement across the OSM endpoint
geometry, with depth/label-based occlusion rejection. Unsupported texels use
training-only median pavement color and the existing granite material.
No extra walking area or surveyed elevation is claimed."""
import json,zipfile,io,cv2,numpy as np
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
o=Path('endpoint-pavement-271');o.mkdir(exist_ok=True)
route=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));p=Path('capture');poses=[x for x in json.load(open(p/'poses.json'))['poses'] if x['role']=='train'];poses.sort(key=lambda q:q['cameraLocalM'][2])
osm=np.array(json.load(open('bund-progress/data/promenade-osm.json'))['rows']);g=route['ground']
def gy(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g.get('planeBands',[]):
  a,b,c=q['planeYXZ'];l,h=q['blendZ'];w=np.clip((z-l)/(h-l),0,1);w=w*w*(3-2*w);y=(1-w)*y+w*(a*x+b*z+c)
 return y
def project(v,w,h):
 n=np.linalg.norm(v,axis=-1);return ((np.arctan2(v[...,0],-v[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/np.maximum(n,1e-6),-1,1))/np.pi)*h-.5).astype(np.float32)
stone=np.asarray(Image.open(io.BytesIO(zipfile.ZipFile('Bund-Integrated-267-Playable-Preview.zip').read('Full-scene/granite.webp'))).convert('RGB'),dtype=np.float32)/255
rows=[]
for direction,lo,hi,sel,cz in [('north',-450,-208,poses[:17],poses[0]['cameraLocalM'][2]),('south',302.075,450,poses[-17:],poses[-1]['cameraLocalM'][2])]:
 # Full OSM promenade extent, with padding for connection correction.
 ss=osm[(osm[:,0]>=lo-3)&(osm[:,0]<=hi+3)]
 xmin=float(np.floor(ss[:,3].min()-12));xmax=float(np.ceil(ss[:,4].max()+12));zmin=float(lo);zmax=float(hi);step=.20
 W=int(np.ceil((xmax-xmin)/step));H=int(np.ceil((zmax-zmin)/step));xx,zz=np.meshgrid(xmin+(np.arange(W,dtype=np.float32)+.5)*(xmax-xmin)/W,zmin+(np.arange(H,dtype=np.float32)+.5)*(zmax-zmin)/H)
 yy=gy(xx,np.full_like(xx,cz))-.03;P=np.stack([xx,yy,zz],-1).astype(np.float32)
 candidate=(xx>=np.interp(zz,osm[:,0],osm[:,3])-10)&(xx<=np.interp(zz,osm[:,0],osm[:,4])+10)
 Csum=np.zeros((*xx.shape,3),np.float32);C2=Csum.copy();weight=np.zeros(xx.shape,np.float32);count=np.zeros(xx.shape,np.uint16);samples=[]
 for q in sel:
  id=q['id'];C=np.array(q['cameraLocalM'],np.float32);Q=np.array(q['rotationCameraToWorld'],np.float32);v=P-C;dist=np.linalg.norm(v,axis=-1);local=v@Q
  lab=np.asarray(Image.open(p/'train'/(id+'-labels.png')));u,w=project(local,lab.shape[1],lab.shape[0]);static=cv2.remap(np.uint8(np.isin(lab,[0,1])),u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
  # Existing sparse stereo is an occlusion veto, not a depth-completion claim.
  d=np.load(p/'depth'/(id+'.npz'));dh,dw=d['shape'];db=np.full((dh,dw),1e6,np.float32);np.minimum.at(db.ravel(),d['index'],d['depth']);db=cv2.erode(db,np.ones((3,3),np.uint8));u,w=project(local,dw,dh);occ=cv2.remap(db,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  ok=candidate&static&(dist<115)&(dist>1)&(occ>=dist*.80)
  if not ok.any():continue
  img=np.asarray(Image.open(Path('full-originals')/(id+'.jpg')).convert('RGB'));u,w=project(local,img.shape[1],img.shape[0]);rgb=cv2.remap(img,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255
  wt=np.where(ok,1/(1+dist/12)**2,0);Csum+=rgb*wt[...,None];C2+=rgb*rgb*wt[...,None];weight+=wt;count+=ok
  if ok.sum()>50:samples.append(rgb[ok][::max(1,ok.sum()//2000)])
 mean=Csum/np.maximum(weight,1e-8)[...,None];std=np.sqrt(np.maximum(C2/np.maximum(weight,1e-8)[...,None]-mean*mean,0).mean(-1));observed=(count>=2)&(std<.10)&candidate
 if samples:
  col=np.median(np.concatenate(samples),axis=0)
 else:col=np.array([.43,.43,.42])
 # Preserve source color where agreement exists. Else repeat the real granite
 # material as explicitly inferred, using the training sample median rather
 # than dark flat gray. Avoid sharp atlas seams through confidence feathering.
 u=np.mod(xx/1.3,1)*stone.shape[1];v=np.mod(zz/1.3,1)*stone.shape[0];tex=cv2.remap(stone,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);tile=np.clip(col[None,None,:]+(tex-tex.mean((0,1)))*.35,0,1)
 blend=cv2.GaussianBlur(observed.astype(np.float32),(7,7),0);smooth=cv2.GaussianBlur(mean*observed[...,None].astype(np.float32),(7,7),0)/np.maximum(blend[...,None],.001);blend=np.clip(blend*1.2,0,1);rgb=np.uint8(np.clip(tile*(1-blend[...,None])+smooth*blend[...,None],0,1)*255+.5)
 name=f'endpoint-{direction}-pavement.webp';Image.fromarray(rgb).save(o/name,quality=90,method=3)
 Image.fromarray(np.uint8(observed)*255).save(o/f'endpoint-{direction}-support.png');row={'direction':direction,'file':name,'boundsXZ':[xmin,zmin,xmax,zmax],'measuredTexels':int(observed.sum()),'candidateTexels':int(candidate.sum()),'textureShape':[W,H],'trainViews':len(sel),'fallbackMedianRGB':col.tolist(),'supportedAreaM2':float(observed.sum()*(xmax-xmin)*(zmax-zmin)/(W*H))};rows.append(row);print(row,flush=True)
json.dump({'source':'andreymaznyak / Mapillary CC BY-SA4.0 training-only static pixel projection; OSM ODbL 1.0 boundaries; inferred terrain slope','rows':rows,'limits':'Color corroborated in two or more training panoramas. Ground geometry and unsupported texture remain inferred; nonwalkable scenery.'},open(o/'report.json','w'),indent=2)
