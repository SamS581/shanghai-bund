"""Freeze source-independent model-projected illuminated patch ROI on exact
native whole-photo holdout cameras. No use of holdout RGB to select cells."""
from pathlib import Path
import json,numpy as np,cv2,struct,subprocess
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-native-low-lights-1183';A=d/'atlas-1184';D=json.load(open(d/'native-low-lights-1183-private.json'));r=json.load(open(A/'report-1184-public.json'));G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));C=json.load(open(p/'north-context-1016/joint-bank-1091/geometry-1091-private.json'));V=[q for q in json.load(open(p/'north-context-1016/views-1016-private.json')) if q['role']=='holdout']
tri=[]
for i,g in enumerate(G):
 o=C.get(str(i),g);v=np.asarray(o['V'],np.float32)
 for j,f in enumerate(o['F']):
  for k in range(1,len(f)-1):tri.append((v[f[0]],v[f[k]],v[f[k+1]],i*1000+j))
ip=A/'holdout-raster.in';op=A/'holdout-raster.out'
with ip.open('wb') as f:
 f.write(struct.pack('ii',len(tri),len(V)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in V:
  H,W=q['shape'];F=q['F'];f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes()+struct.pack('iiffff',W,H,F,F,W/2,H/2))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True);rows=[];proof=Image.new('RGB',(1350,3*340),'#222');draw=ImageDraw.Draw(proof)
with op.open('rb') as f:
 for j,q in enumerate(V):
  H,W=q['shape'];ids=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);Z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);xx,yy=np.meshgrid(np.arange(W),np.arange(H));F=q['F'];R=np.array(q['R']);cp=np.array(q['C']);ray=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],axis=-1);world=(ray*np.where(ids>=0,Z,0.)[...,None])@R+cp
  M=np.zeros((H,W),float);low=(ids>=0)&(world[...,1]>-.6)&(world[...,1]<45.)&(Z>180)&(Z<2500)
  for f0 in r['rows']:
   key=f0['faceKey'];a=D['faces'][str(key)];sel=(ids==key)&low
   if not sel.any():continue
   Q=world[sel];u=(Q-np.array(a['A']))@np.array(a['T'])/a['widthM'];v=(Q[:,1]-a['y0'])/(a['y1']-a['y0'])
   tex=np.asarray(Image.open(A/f0['texture']))[:,:,3];th,tw=tex.shape
   alpha=cv2.remap(tex,(u*tw-.5).astype('f4').reshape(-1,1),((1-v)*th-.5).astype('f4').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()/255
   M[sel]=alpha
  mask=(M>.12);Image.fromarray(mask.astype('u1')*255).save(A/(q['name']+'-patch-roi-private.png'));Image.fromarray(low.astype('u1')*255).save(A/(q['name']+'-low-roi-private.png'));rows.append({'case':q['name'],'patchMaskPixels':int(mask.sum()),'allModeledLowBankPixels':int(low.sum()),'role':'whole-photo native holdout'})
  ref=Image.open(p/'north-context-1016'/(q['name']+'-private.png')).convert('RGB');rgb=np.asarray(ref);a=rgb.copy();a[~mask]=np.uint8(a[~mask]*.25);proof.paste(ref.resize((450,320)),(0,340*j));proof.paste(Image.fromarray(a).resize((450,320)),(450,340*j));draw.text((0,340*j+322),q['name']+' independent source',fill='white');draw.text((450,340*j+322),f'fixed projected qualified light ROI {mask.sum()} px',fill='white')
proof.save(A/'holdout-roi-proof-private.jpg',quality=92);(A/'holdout-roi-1185-public.json').write_text(json.dumps({'rows':rows,'limits':'Projected visible authored geometry ROI for source-trained light cells. Holdout RGB never used to choose lights. Model occlusion only.'},indent=2));print(rows)
