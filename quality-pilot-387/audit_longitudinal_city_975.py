"""Actual calibrated north/south source silhouettes versus exported model
geometry. Source training only, eroded semantic masks. Diagnostic excludes
authored objects omitted from city export, hence only positive contradictions
are considered; a missing-model pixel is not proof of missing geometry."""
from pathlib import Path
import os,struct,json,subprocess
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,maximum_filter
import cv2
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'longitudinal-city-975';d.mkdir(exist_ok=True)
geo=json.load(open(p/'west-context-959-faces-private.json'));train=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
W,H=640,320;F=W/(2*np.tan(np.deg2rad(54)));cases=[]
for target in [-185,-140,-75,10,90,175,245]:
 q=min(train,key=lambda q:abs(q['cameraLocalM'][2]-target))
 for h,fw0 in [('north',np.array([-.14,0,-1.])),('south',np.array([-.14,0,1.]))]:
  fw0[1]=.12;fw=fw0/np.linalg.norm(fw0);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);cases.append((q,h,R))
tri=[]
for i,o in enumerate(geo):
 v=np.asarray(o['verticesWorldM'],np.float32)
 for face in o['faces']:
  for k in range(1,len(face)-1):tri.append((v[face[0]],v[face[k]],v[face[k+1]],i))
with open(d/'raster-input-private.bin','wb') as f:
 f.write(struct.pack('iiiif',len(tri),len(cases),W,H,F))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q,h,R in cases:f.write(np.asarray(q['cameraLocalM'],np.float32).tobytes()+R.astype('f4').tobytes())
subprocess.run(['/tmp/raster-city-975',str(d/'raster-input-private.bin'),str(d/'raster-output-private.bin')],check=True)
yy,xx=np.mgrid[:H,:W];ray0=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1)
out=[];rows={};names={}
grid=Image.new('RGB',(W*2,len(cases)//2*(H+24)),'#222');dr=ImageDraw.Draw(grid)
with open(d/'raster-output-private.bin','rb') as f:
 for j,(q,h,R) in enumerate(cases):
  ID=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);D=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W)
  rays=ray0@R;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);rays=rays@np.asarray(q['rotationCameraToWorld'])
  U=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi
  sid=q['id'];L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));lh,lw=L.shape
  sky=minimum_filter((L==10).astype('u1'),size=11,mode=('nearest','wrap'))>0
  build=minimum_filter((L==2).astype('u1'),size=7,mode=('nearest','wrap'))>0
  lxy=(np.clip((V*lh).astype(int),0,lh-1),(U*lw).astype(int)%lw)
  raw=np.asarray(Image.open(Path('capture/train')/(sid+'-rgb.webp')).convert('RGB'));rh,rw=raw.shape[:2]
  gray=raw.astype('f4')@np.array([.2126,.7152,.0722],dtype='f4');rng=maximum_filter(gray,size=7,mode=('nearest','wrap'))-minimum_filter(gray,size=7,mode=('nearest','wrap'))
  rxy=(np.clip((V*rh).astype(int),0,rh-1),(U*rw).astype(int)%rw)
  S=sky[lxy]&(rng[rxy]<15);B=build[lxy];contr=S&(ID>=0)&(D>12)
  im=cv2.remap(raw,(U*rw-.5).astype('f4'),(V*rh-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  vis=im.copy();vis[contr]=(vis[contr]*.3+np.array([255,24,65])*.7).astype('u1')
  for i in np.unique(ID[ID>=0]):
   count=int((ID==i).sum());bad=int((contr&(ID==i)).sum());good=int((B&(ID==i)).sum())
   if bad>5:rows.setdefault(int(i),[]).append({'view':j,'stationM':q['cameraLocalM'][2],'heading':h,'skyContradictions':bad,'observedBuildingOverlap':good,'modeledPixelCount':count})
  xy=(j%2*W,j//2*(H+24));grid.paste(Image.fromarray(vis),xy);dr.text((xy[0]+5,xy[1]+H+4),f'{h} {q["cameraLocalM"][2]:.1f}m | magenta: geometry inside conservative source sky',fill='white')
  np.savez_compressed(d/f'view-{j:02d}-private.npz',ids=ID,depth=D,confirmedSky=S,confirmedBuilding=B,contradiction=contr)
  out.append({'stationM':q['cameraLocalM'][2],'heading':h,'skyContradictions':int(contr.sum()),'modeledPixels':int((ID>=0).sum()),'trainingID':sid,'cameraWorldM':q['cameraLocalM'],'R':R.tolist(),'focalPx':F})
result=[]
for i,r in rows.items():
 if len(r)<2:continue
 o=geo[i];v=np.asarray(o['verticesWorldM']);count=sum(q['skyContradictions'] for q in r)
 if count<30:continue
 result.append({'object':o['object'],'generic':o['generic'],'views':r,'contradictions':count,'boundsMinM':v.min(0).tolist(),'boundsMaxM':v.max(0).tolist()})
result.sort(key=lambda q:q['contradictions'],reverse=True);grid.save(d/'longitudinal-sky-audit-private.jpg',quality=91)
(d/'audit-975-private.json').write_text(json.dumps({'sourceCases':out,'repeatContradictions':result},indent=2))
report={'sourceViews':len(cases),'exportedObjects':len(geo),'exportedTriangles':len(tri),'repeatedContradictoryObjects':len(result),'genericContradictoryObjects':sum(r['generic'] for r in result),'topGeneric':[{k:r[k] for k in ('object','contradictions','boundsMinM','boundsMaxM')} for r in result if r['generic']][:15],'limits':'Training images only; conservative eroded source sky, nearest rasterized exported geometry. Authored replacements can be absent from export; contradictions diagnose candidate height/plan alignment, not exact replacement geometry.'}
(d/'audit-975-public.json').write_text(json.dumps(report,indent=2));print(report)
