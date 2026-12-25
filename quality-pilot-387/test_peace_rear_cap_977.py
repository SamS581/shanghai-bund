"""Test a single previously frozen conservative cap on the generic rear block
of Peace Hotel. Landmark meshes are not edited. Independently reserved whole
photo masks are read only after geometric cap is fixed from training sky hits."""
import numpy as np,json,struct,subprocess,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,maximum_filter
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');r=p/'longitudinal-city-975';d=p/'peace-rear-cap-977';d.mkdir(exist_ok=True)
g=json.load(open(p/'west-context-959-faces-private.json'))
idx=next(i for i,q in enumerate(g) if q['object']=='solid building 177998986')
audit=json.load(open(r/'audit-975-private.json'))
V=np.asarray(g[idx]['verticesWorldM']);base=float(V[:,1].min());old=float(V[:,1].max());assert abs(old-44.6)<.01
W,H=640,320;F=W/(2*np.tan(np.deg2rad(54)));rr,cc=np.mgrid[:H,:W];ray=np.stack(((cc+.5-W/2)/F,(rr+.5-H/2)/F,np.ones_like(cc)),axis=-1)
caps=[]
for j in [4,6]:
 a=np.load(r/f'view-{j:02d}-private.npz');q=audit['sourceCases'][j];m=(a['ids']==idx)&a['contradiction'];world=np.array(q['cameraWorldM'])+(ray[m]@np.array(q['R']))*a['depth'][m,None];caps.append(float(np.percentile(world[:,1],5)))
cap=min(caps)-.25;assert 35<cap<old-3
poses=json.load(open('capture/poses.json'))['poses'];holdout=[q for q in poses if q['role']=='holdout']
if not holdout:holdout=[q for q in poses if q['role']!='train']
# Freeze positions on either side of two training stations before image read.
res=[min(holdout,key=lambda q:abs(q['cameraLocalM'][2]-z)) for z in [-82,-52,-12,20]];assert len({q['id'] for q in res})==4
fw=np.array([-.14,.12,-1.]);fw/=np.linalg.norm(fw);x=np.cross(fw,[0,1,0]);x/=np.linalg.norm(x);y=np.cross(fw,x);R=np.stack([x,y,fw])
cases=[(np.array(q['cameraWorldM']),R0) for q,R0 in [(q,np.array(q['R'])) for q in audit['sourceCases']]]+[(np.array(q['cameraLocalM']),R) for q in res]
def run(tag,cap0):
 tri=[]
 for i,o in enumerate(g):
  v=np.array(o['verticesWorldM'],np.float32)
  if i==idx:v[:,1]=base+(v[:,1]-base)*(cap0-base)/(old-base)
  for face in o['faces']:
   for k in range(1,len(face)-1):tri.append((v[face[0]],v[face[k]],v[face[k+1]],i))
 with open(d/(tag+'-input-private.bin'),'wb') as f:
  f.write(struct.pack('iiiif',len(tri),len(cases),W,H,F))
  for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
  for C,Q in cases:f.write(C.astype('f4').tobytes()+Q.astype('f4').tobytes())
 subprocess.run(['/tmp/raster-city-975',str(d/(tag+'-input-private.bin')),str(d/(tag+'-private.bin'))],check=True)
 out=[]
 with open(d/(tag+'-private.bin'),'rb') as f:
  for i in cases:
   ID=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);f.read(W*H*4);out.append(ID)
 return out
I=run('baseline',old);J=run('candidate',cap)
rows=[];grid=Image.new('RGB',(W*3,4*(H+25)),'#222');draw=ImageDraw.Draw(grid)
for j in range(len(cases)):
 if j<14:
  a=np.load(r/f'view-{j:02d}-private.npz');S=a['confirmedSky'];B=a['confirmedBuilding'];station=audit['sourceCases'][j]['stationM']
  if not np.any(I[j]==idx):continue
 else:
  q=res[j-14];sid=q['id'];station=q['cameraLocalM'][2];rays=ray@R;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);rays=rays@np.asarray(q['rotationCameraToWorld'])
  U=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi
  L=np.asarray(Image.open(Path('capture/holdout')/(sid+'-labels.png')));h,w=L.shape[:2];lxy=(np.clip((V*h).astype(int),0,h-1),(U*w).astype(int)%w)
  raw=np.asarray(Image.open(Path('capture/holdout')/(sid+'-rgb.webp')).convert('RGB'));h,w=raw.shape[:2];gray=raw.astype('f4')@np.array([.2126,.7152,.0722],dtype='f4');rng=maximum_filter(gray,size=7,mode=('nearest','wrap'))-minimum_filter(gray,size=7,mode=('nearest','wrap'))
  rxy=(np.clip((V*h).astype(int),0,h-1),(U*w).astype(int)%w)
  S=(minimum_filter((L==10).astype('u1'),size=11,mode=('nearest','wrap'))[lxy]>0)&(rng[rxy]<15)
  B=minimum_filter((L==2).astype('u1'),size=7,mode=('nearest','wrap'))[lxy]>0
  im=cv2.remap(raw,(U*w-.5).astype('f4'),(V*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  for k,Z in enumerate([I[j],J[j]]):
   img=im.copy();m=S&(Z==idx);img[m]=(img[m]*.25+np.array([255,20,60])*.75).astype('u1')
   lost=B&(I[j]==idx)&(J[j]<0)
   if k==1:img[lost]=(img[lost]*.3+np.array([28,230,255])*.7).astype('u1')
   grid.paste(Image.fromarray(img),((k+1)*W,(j-14)*(H+25)))
  grid.paste(Image.fromarray(im),(0,(j-14)*(H+25)));draw.text((5,(j-14)*(H+25)+H+3),f'Whole-photo holdout z={station:.1f} m | source, baseline, cap candidate | magenta sky hit, cyan lost building',fill='white')
 s0=(I[j]==idx)&S;s1=(J[j]==idx)&S;b0=(I[j]==idx)&B
 rows.append({'role':'training' if j<14 else 'whole-photo-holdout','stationM':station,'baselineSkyHits':int(s0.sum()),'candidateSkyHits':int(s1.sum()),'previousBuildingHits':int(b0.sum()),'lostBuildingCoverage':int((b0&(J[j]<0)).sum()),'clearedSkyRays':int((s0&(J[j]<0)).sum())})
grid.save(d/'reserved-silhouette-comparison-private.jpg',quality=92)
T=[x for x in rows if x['role']=='training'];H0=[x for x in rows if x['role']=='whole-photo-holdout']
def agg(a): return {k:sum(q[k] for q in a) for k in ['baselineSkyHits','candidateSkyHits','previousBuildingHits','lostBuildingCoverage','clearedSkyRays']}
t=agg(T);h=agg(H0);passed=(h['baselineSkyHits']>30 and h['candidateSkyHits']<=h['baselineSkyHits']*.55 and h['lostBuildingCoverage']<max(10,h['previousBuildingHits']*.03) and h['clearedSkyRays']>2*h['lostBuildingCoverage'])
rep={'object':g[idx]['object'],'originalTopM':old,'candidateTopM':cap,'baseM':base,'heightConstraintTrainedOn2Views':caps,'training':t,'wholePhotoHoldouts':h,'rows':rows,'stagedForActualRender':bool(passed),'limits':'Candidate fixed from training sky only; skyline validation against 4 untouched whole-photo holdouts. Exported city-only geometry means silhouette, not full photo appearance. Existing landmark and iconic roof untouched.'};(d/'evaluation-977-public.json').write_text(json.dumps(rep,indent=2));print(rep)
