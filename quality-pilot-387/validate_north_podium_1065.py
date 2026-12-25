"""Independent reserved camera projection of frozen podium/tower candidate.
Rerasterize entire 244 mesh subset to account for revealed geometry.
No fitting on holdout; real full-scene render still needed."""
import json,numpy as np,struct,subprocess,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import minimum_filter
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'geometry-audit-1061';G=json.load(open(p/'actual-north-context-1029-private.json'));id=next(i for i,q in enumerate(G) if '1561003242' in q['object']);V=[q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='holdout'];P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];cand=json.load(open(d/'podium-tower-1062-geometry-private.json'));H,W=V[0]['shape'];F=V[0]['F']
boxfaces=[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
def raster(variant):
 tri=[]
 for i,o in enumerate(G):
  if variant=='candidate' and i==id:obs=[(np.asarray(cand[n],np.float32),boxfaces) for n in ['podium','tower']]
  else:obs=[(np.asarray(o['V'],np.float32),o['F'])]
  for v,faces in obs:
   for f in faces:
    for j in range(1,len(f)-1):tri.append((v[f[0]],v[f[j]],v[f[j+1]],i))
 a=d/(variant+'-1065-input-private.bin');b=d/(variant+'-1065-output-private.bin')
 with open(a,'wb') as f:
  f.write(struct.pack('iiiif',len(tri),len(V),W,H,F))
  for x,y,z,i in tri:f.write(x.tobytes()+y.tobytes()+z.tobytes()+struct.pack('i',i))
  for q in V:f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes())
 subprocess.run(['/tmp/raster-city-975',str(a),str(b)],check=True)
 with open(b,'rb') as f:
  A=[]
  for q in V:
   ID=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);dep=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);A.append(ID)
 return A
base=raster('base');new=raster('candidate')
yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1);rows=[];out=Image.new('RGB',(W*2,3*(H+28)),'#222');font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',18);dr=ImageDraw.Draw(out)
for i,q in enumerate(V):
 a=rays@np.asarray(q['R']);a/=np.linalg.norm(a,axis=-1,keepdims=True);cam=min(P,key=lambda s:np.linalg.norm(np.array(s['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(cam['cameraLocalM'])-q['C'])<.1;a=a@np.asarray(cam['rotationCameraToWorld'])
 u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/holdout')/(cam['id']+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];sky=minimum_filter((L0==10).astype('u1'),size=5)>0;build=minimum_filter((L0==2).astype('u1'),size=3)>0
 row={'case':q['name'],'oldTargetSkyFalse':int(((base[i]==id)&sky).sum()),'newTargetSkyFalse':int(((new[i]==id)&sky).sum()),'allOldSkyFalse':int(((base[i]>=0)&sky).sum()),'allNewSkyFalse':int(((new[i]>=0)&sky).sum()),'allOldBuildingOverlap':int(((base[i]>=0)&build).sum()),'allNewBuildingOverlap':int(((new[i]>=0)&build).sum()),'oldTargetBuildingOverlap':int(((base[i]==id)&build).sum()),'newTargetBuildingOverlap':int(((new[i]==id)&build).sum())};rows.append(row)
 I=np.asarray(Image.open(p/(q['name']+'-private.png')).convert('RGB'))
 for j,A in enumerate([base[i],new[i]]):
  im=I.copy();bad=(A==id)&sky;im[bad]=(im[bad]*.22+np.array([255,20,55])*.78).astype('u1');good=(A==id)&build;im[good]=(im[good]*.8+np.array([15,210,120])*.2).astype('u1');out.paste(Image.fromarray(im),(j*W,i*(H+28)));dr.text((j*W+4,i*(H+28)+H+2),q['name']+(' original' if not j else ' frozen two-volume candidate')+' | red sky conflict',font=font,fill='white')
out.save(d/'podium-tower-1065-reserve-private.jpg',quality=92)
r={'rows':rows,'oldAllTargetSkyFalse':sum(q['oldTargetSkyFalse'] for q in rows),'newAllTargetSkyFalse':sum(q['newTargetSkyFalse'] for q in rows),'oldAllBuildingOverlap':sum(q['allOldBuildingOverlap'] for q in rows),'newAllBuildingOverlap':sum(q['allNewBuildingOverlap'] for q in rows),'limits':'Reserved source geometry mask comparison on identical 244 mesh subset, not actual full shader or render. No holdout used to fit. Candidate remains experimental.'}
(d/'podium-tower-1065-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
