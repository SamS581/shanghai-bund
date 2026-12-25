"""Calibrated TRAIN-only z-buffer of 244 actual exported north city meshes.
Compare eroded source sky/building labels, name visible contradictory blocks.
Subset export cannot establish missing geometry or whole-scene occlusion."""
import numpy as np,cv2,json,struct,subprocess
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import minimum_filter
from pathlib import Path
p=Path(__file__).resolve().parent;d=p/'north-context-1016';out=d/'geometry-audit-1061';out.mkdir(exist_ok=True)
G=json.load(open(d/'actual-north-context-1029-private.json'));V=[q for q in json.load(open(d/'views-1016-private.json')) if q['role']=='train'];P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
H,W=V[0]['shape'];F=V[0]['F'];tri=[]
for i,o in enumerate(G):
 v=np.asarray(o['V'],np.float32)
 for f in o['F']:
  for j in range(1,len(f)-1):tri.append((v[f[0]],v[f[j]],v[f[j+1]],i))
fi=out/'raster-1061-input-private.bin';fo=out/'raster-1061-output-private.bin'
with open(fi,'wb') as f:
 f.write(struct.pack('iiiif',len(tri),len(V),W,H,F))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in V:f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes())
subprocess.run(['/tmp/raster-city-975',str(fi),str(fo)],check=True)
yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1);rows={};proof=Image.new('RGB',(1800,4*665),'#222');font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
with open(fo,'rb') as f:
 for j,q in enumerate(V):
  ID=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);depth=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W)
  a=rays@np.asarray(q['R']);a/=np.linalg.norm(a,axis=-1,keepdims=True)
  cam=min(P,key=lambda s:np.linalg.norm(np.array(s['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(cam['cameraLocalM'])-q['C'])<.1
  a=a@np.asarray(cam['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
  L=np.asarray(Image.open(Path('capture/train')/(cam['id']+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw]
  sky=minimum_filter((L0==10).astype('u1'),size=5)>0;building=minimum_filter((L0==2).astype('u1'),size=3)>0
  im=np.asarray(Image.open(d/(q['name']+'-private.png')).convert('RGB'));overlay=im.copy();bad=sky&(ID>=0);overlay[bad]=(overlay[bad]*.25+np.array([255,24,75])*.75).astype('u1')
  for i in np.unique(ID[ID>=0]):
   m=ID==i;n=int(m.sum());B=int((m&bad).sum());b=int((m&building).sum())
   if n<20:continue
   y,x=np.where(m);rows.setdefault(int(i),[]).append({'case':q['name'],'visiblePixels':n,'skyContradictionPixels':B,'buildingOverlapPixels':b,'bbox':[int(x.min()),int(y.min()),int(x.max()),int(y.max())]})
  I=Image.fromarray(overlay);dr=ImageDraw.Draw(I);dr.text((5,5),q['name']+' | magenta = exported nearest mesh inside conservative sky',font=font,fill='white',stroke_width=2,stroke_fill='black')
  for i,rs in rows.items():
   if rs[-1]['case']!=q['name'] or rs[-1]['visiblePixels']<250:continue
   k=rs[-1]['bbox'];dr.rectangle(k,outline='#e4b85c',width=1);dr.text((k[0],k[1]),str(i),font=font,fill='#ffdc8c',stroke_width=2,stroke_fill='black')
  proof.paste(I,(j%2*900,j//2*665));np.savez_compressed(out/(q['name']+'-raster-1061-private.npz'),ids=ID,depth=depth,sky=sky,building=building)
records=[]
for i,rs in rows.items():
 n=sum(q['visiblePixels'] for q in rs);bad=sum(q['skyContradictionPixels'] for q in rs);build=sum(q['buildingOverlapPixels'] for q in rs)
 records.append({'id':i,'object':G[i]['object'],'boundsM':G[i]['boundsM'],'visiblePixels':n,'skyContradictionPixels':bad,'trainingSkyFraction':bad/max(n,1),'trainingBuildingOverlap':build/max(n,1),'views':rs})
records.sort(key=lambda q:q['skyContradictionPixels'],reverse=True)
(out/'geometry-audit-1061-private.json').write_text(json.dumps(records,indent=2));proof.save(out/'proof-1061-private.jpg',quality=92)
r={'exportedMeshes':len(G),'triangles':len(tri),'sourceTrainingViews':len(V),'visibleObjects':len(records),'topSkyContradictions':[{k:q[k] for k in ['object','boundsM','visiblePixels','skyContradictionPixels','trainingSkyFraction','trainingBuildingOverlap']} for q in records[:15]],'limits':'Subset of actual enabled mesh export at dusk; projected nearest identity and eroded source semantic mask only. Missing geometry and actual shader visibility require true scene checks. No geometry changed.'}
(out/'audit-1061-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
