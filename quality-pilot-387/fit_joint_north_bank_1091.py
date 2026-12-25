"""Joint structural correction: actual mapped Hyatt podium/towers plus
neighboring low-rise footprints that prior geometric extrapolation stretched
into false high-rise blocks. Heights from independent supported stereo point
quantiles in each mapped footprint; correct together rather than fit one
wrong mass against the other. All geometry decisions from training only."""
import json,numpy as np,cv2,struct,subprocess
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from scipy.ndimage import minimum_filter
p=Path(__file__).resolve().parent;s=p/'north-context-1016';d=s/'joint-bank-1091';d.mkdir(exist_ok=True);G=json.load(open(s/'actual-north-context-1029-private.json'));D=np.load(p/'north-city-native-1023/world-points-1023-private.npz');P=D['points'];T=json.load(open(s/'hotel-twins-1084/geometry-1084-private.json'));candidate={x['id']:{'object':x['object'],'V':x['vertices'],'F':x['faces'],'method':'fitted individual mapped hotel part'} for x in T['towers']};x=T['podium'];candidate[x['id']]={'object':x['object'],'V':x['vertices'],'F':x['faces'],'method':'mapped four-level podium estimated 17.5m'};rows=[]
for i in [76,92,87]:
 v=np.asarray(G[i]['V']);poly=cv2.convexHull(v[:,[0,2]].astype('f4')).reshape(-1,2);mask=np.array([cv2.pointPolygonTest(poly,tuple(map(float,x)),False)>=0 for x in P[:,[0,2]]]);Y=P[mask,1];q=np.percentile(Y,[10,50,90,95,98,99,100]);top=float(np.ceil(q[3]+1.8));top=min(top,float(q[-1]+1.8));V=v.copy();V[V[:,1]>0,1]=top;candidate[i]={'object':G[i]['object'],'V':V.tolist(),'F':G[i]['F'],'method':'within footprint supported depth 95th percentile plus 1.8m inferred roof margin'};rows.append({'object':G[i]['object'],'withinFootprintPointCount':len(Y),'heightQuantilesM':q.tolist(),'originalTopM':float(v[:,1].max()),'candidateTopM':top})
(d/'geometry-1091-private.json').write_text(json.dumps(candidate,indent=2));print(rows,flush=True)
V=json.load(open(s/'views-1016-private.json'));poses=json.load(open('capture/poses.json'))['poses'];W,H=V[0]['shape'][1],V[0]['shape'][0];F=V[0]['F'];ids=np.array(list(candidate))
def raster(which):
 tri=[]
 for i,o in enumerate(G):
  if which and i in candidate:o=candidate[i]
  v=np.asarray(o['V'],np.float32)
  for face in o['F']:
   for j in range(1,len(face)-1):tri.append((v[face[0]],v[face[j]],v[face[j+1]],i))
 fi=d/('candidate' if which else 'base');ip=fi.with_suffix('.in');op=fi.with_suffix('.out')
 with open(ip,'wb') as f:
  f.write(struct.pack('iiiif',len(tri),len(V),W,H,F))
  for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
  for q in V:f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes())
 subprocess.run(['/tmp/raster-city-975',str(ip),str(op)],check=True);return op
f0=open(raster(False),'rb');f1=open(raster(True),'rb');yy,xx=np.mgrid[:H,:W];r0=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1);metrics=[];proof=Image.new('RGB',(3*480,10*350),'#222');dr=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
for j,q in enumerate(V):
 maps=[]
 for f in [f0,f1]:
  id=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);dep=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);maps.append(id)
 rays=r0@np.asarray(q['R']);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);pose=min([a for a in poses if a['role']==q['role']],key=lambda a:np.linalg.norm(np.array(a['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(pose['cameraLocalM'])-q['C'])<.1;rays=rays@np.asarray(pose['rotationCameraToWorld']);u=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi;L=np.asarray(Image.open(Path('capture')/q['role']/(pose['id']+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];sky=minimum_filter((L0==10).astype('u1'),size=5)>0;build=minimum_filter((L0==2).astype('u1'),size=3)>0;A,B=maps;target=np.isin(A,ids)|np.isin(B,ids);row={'case':q['name'],'role':q['role'],'baseTargetSkyFalse':int((sky&target&(A>=0)).sum()),'candidateTargetSkyFalse':int((sky&target&(B>=0)).sum()),'baseAllBuilding':int((build&(A>=0)).sum()),'candidateAllBuilding':int((build&(B>=0)).sum())};metrics.append(row)
 if q['role']=='holdout':
  im=np.asarray(Image.open(s/(q['name']+'-private.png')).convert('RGB'));idx=sum(1 for k in metrics if k['role']=='holdout')-1
  for col,ID in enumerate([None,A,B]):
   out=im.copy()
   if ID is not None:
    m=sky&(ID>=0)&target;out[m]=(out[m]*.2+np.array([255,25,75])*.8).astype('u1');c=build&(ID<0)&target;out[c]=(out[c]*.3+np.array([30,210,245])*.7).astype('u1')
   I=Image.fromarray(out);I.thumbnail((480,330));proof.paste(I,(480*col,350*idx));dr.text((480*col+4,350*idx+330),q['name']+' | '+['photo','original','joint candidate'][col],font=font,fill='white')
proof.crop((0,0,1440,1050)).save(d/'reserve-1091-proof-private.jpg',quality=93);report={'heightEvidence':rows,'rows':metrics,'limits':'Training-only height quantiles restricted to actual mapped footprint, independent source-camera z-buffer comparison on frozen candidate. Sparse samples and inferred margins; no whole-scene render or exact height assertion.'};(d/'report-1091-public.json').write_text(json.dumps(report,indent=2));print(metrics,flush=True)
